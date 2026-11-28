"""Multi-person YOLO11-Pose + ByteTrack analysis, active pair selection & occlusion interpolation."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from ultralytics import YOLO

from .config import PairChangeEvent, ROIConfig, TrackerConfig, VideoMetadata
from .video_io import FFmpegFrameReader, compute_even_dimensions, read_sample_frames, rotate_frame_cw

logger = logging.getLogger("clavel")

# COCO 17-keypoint indices
KPT_NOSE = 0
KPT_L_EAR = 3
KPT_R_EAR = 4
KPT_L_SHOULDER = 5
KPT_R_SHOULDER = 6
KPT_L_ELBOW = 7
KPT_R_ELBOW = 8
KPT_L_WRIST = 9
KPT_R_WRIST = 10
KPT_L_HIP = 11
KPT_R_HIP = 12
KPT_L_ANKLE = 15
KPT_R_ANKLE = 16


@dataclass
class PersonObservation:
    """Compact per-step pose and motion observation for one tracked person."""

    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2] in native source pixels, float32
    torso: tuple[float, float]
    height: float
    in_roi: bool
    edge_dist: float
    arm_activity: float  # body-heights / sec
    body_speed: float  # body-heights / sec
    facing: Optional[tuple[float, float]] = None
    wrists: tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]] = (None, None)
    guard_ratio: float = 0.5  # fraction of visible wrists held up near guard/chest/head level
    keypoints: Optional[np.ndarray] = None  # (17, 3) stored only when debug overlay needs it


@dataclass
class StepRecord:
    """All tracked observations and active pair decision at one analysis timestamp."""

    step_idx: int
    timestamp: float
    observations: dict[int, PersonObservation]
    active_pair: Optional[tuple[int, int]]
    active_score: float
    best_pair: Optional[tuple[int, int]]
    best_score: float


@dataclass
class TrackAnalysisResult:
    """Full Pass-1 analysis output passed to framing, highlights, and debug modules."""

    metadata: VideoMetadata
    analysis_fps: float
    start_sec: float
    end_sec: float
    steps: list[StepRecord]
    pair_changes: list[PairChangeEvent]
    # Per track_id sparse timeline: list of (timestamp, bbox[4])
    track_bboxes: dict[int, list[tuple[float, np.ndarray]]] = field(default_factory=dict)


def resolve_device(requested: str) -> tuple[str, bool]:
    """Select GPU (CUDA or ROCm via PyTorch CUDA interface) if available, else CPU."""
    req = requested.strip().lower()
    cuda_ok = torch.cuda.is_available()

    if req == "cpu":
        logger.info("Compute device: CPU (forced via --device cpu)")
        return "cpu", False

    if req == "auto":
        if cuda_ok:
            backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info("GPU acceleration detected (%s): %s (%.1f GB VRAM)", backend, name, vram_gb)
            return "cuda:0", True
        logger.info("No CUDA/ROCm GPU detected, falling back to CPU.")
        return "cpu", False

    # Explicit CUDA device requested
    if req.startswith("cuda") and not cuda_ok:
        logger.warning("Device '%s' requested but CUDA/ROCm unavailable; falling back to CPU.", requested)
        return "cpu", False

    return requested, cuda_ok and req.startswith("cuda")


def format_device_label(device: str, has_cuda: bool) -> str:
    """Return a concise human-readable compute device label for the CLI header."""
    if not has_cuda:
        return "CPU"
    try:
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        name = torch.cuda.get_device_name(0)
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon "):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        return f"{name} ({backend})"
    except Exception:
        return device


def _extract_anchor_point(
    bbox: np.ndarray,
    kpts: Optional[np.ndarray],
    kpt_conf: float,
) -> tuple[float, float]:
    """Estimate lower-body ground contact anchor point for reliable ring-ROI testing."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    cx = 0.5 * (x1 + x2)
    h = max(y2 - y1, 1.0)
    fallback = (cx, y1 + 0.85 * h)

    if kpts is None:
        return fallback

    ankles = [kpts[i, :2] for i in (KPT_L_ANKLE, KPT_R_ANKLE) if kpts[i, 2] >= kpt_conf]
    hips = [kpts[i, :2] for i in (KPT_L_HIP, KPT_R_HIP) if kpts[i, 2] >= kpt_conf]
    if ankles:
        ax = float(np.mean([p[0] for p in ankles]))
        ay = float(np.mean([p[1] for p in ankles]))
        if hips:
            hy = float(np.mean([p[1] for p in hips]))
            # Pull slightly above sole level so boxers standing near apron edge stay inside ROI
            ay = 0.75 * ay + 0.25 * hy
        return ax, ay
    return fallback


def _extract_torso_center(
    bbox: np.ndarray,
    kpts: Optional[np.ndarray],
    kpt_conf: float,
) -> tuple[float, float]:
    """Compute torso midpoint from shoulders & hips, falling back to bbox center."""
    cx = 0.5 * float(bbox[0] + bbox[2])
    cy = 0.5 * float(bbox[1] + bbox[3])
    if kpts is None:
        return cx, cy

    pts = [
        kpts[i, :2]
        for i in (KPT_L_SHOULDER, KPT_R_SHOULDER, KPT_L_HIP, KPT_R_HIP)
        if kpts[i, 2] >= kpt_conf
    ]
    if len(pts) >= 2:
        arr = np.array(pts, dtype=np.float32)
        return float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
    return cx, cy


def _extract_facing_vector(
    kpts: Optional[np.ndarray],
    torso: tuple[float, float],
    kpt_conf: float,
) -> Optional[tuple[float, float]]:
    """Estimate 2D forward facing direction from guard/wrists and nose relative to shoulders."""
    if kpts is None:
        return None

    vx, vy = 0.0, 0.0
    weight_sum = 0.0

    shoulders = [kpts[i, :2] for i in (KPT_L_SHOULDER, KPT_R_SHOULDER) if kpts[i, 2] >= kpt_conf]
    sh_mid = np.mean(shoulders, axis=0) if shoulders else np.array(torso, dtype=np.float32)

    # Guard / punch extension direction (wrists relative to shoulder midpoint)
    wrists = [kpts[i, :2] for i in (KPT_L_WRIST, KPT_R_WRIST) if kpts[i, 2] >= kpt_conf]
    if wrists:
        w_mid = np.mean(wrists, axis=0)
        d = w_mid - sh_mid
        norm = float(np.hypot(d[0], d[1]))
        if norm > 5.0:
            vx += 0.65 * float(d[0]) / norm
            vy += 0.65 * float(d[1]) / norm
            weight_sum += 0.65

    # Head direction (nose relative to ear/shoulder midpoint)
    if kpts[KPT_NOSE, 2] >= kpt_conf:
        ears = [kpts[i, :2] for i in (KPT_L_EAR, KPT_R_EAR) if kpts[i, 2] >= kpt_conf]
        ref = np.mean(ears, axis=0) if ears else sh_mid
        d = kpts[KPT_NOSE, :2] - ref
        norm = float(np.hypot(d[0], d[1]))
        if norm > 3.0:
            vx += 0.35 * float(d[0]) / norm
            vy += 0.35 * float(d[1]) / norm
            weight_sum += 0.35

    if weight_sum == 0.0:
        return None
    total_norm = float(np.hypot(vx, vy))
    if total_norm < 1e-4:
        return None
    return vx / total_norm, vy / total_norm


class _PrevPoseState:
    """Stores previous pose sample for computing normalized arm and torso speeds."""

    __slots__ = ("timestamp", "torso", "rel_joints", "abs_joints")

    def __init__(
        self,
        timestamp: float,
        torso: tuple[float, float],
        rel_joints: dict[int, tuple[float, float]],
        abs_joints: dict[int, tuple[float, float]],
    ) -> None:
        self.timestamp = timestamp
        self.torso = torso
        self.rel_joints = rel_joints
        self.abs_joints = abs_joints


class DynamicPairSelector:
    """Sliding-window active pair scorer with hysteresis for smooth boxer rotations."""

    def __init__(self, config: TrackerConfig) -> None:
        self.cfg = config
        self.window: deque[tuple[float, dict[int, PersonObservation]]] = deque()
        self.current_pair: Optional[tuple[int, int]] = None
        self.candidate_pair: Optional[tuple[int, int]] = None
        self.candidate_since: Optional[float] = None
        self.current_lost_since: Optional[float] = None
        self.first_seen_pos: dict[int, tuple[float, tuple[float, float], float]] = {}
        self.last_known_pos: dict[int, tuple[float, tuple[float, float], float]] = {}
        self.pair_changes: list[PairChangeEvent] = []

    def update(
        self,
        step_idx: int,
        timestamp: float,
        observations: dict[int, PersonObservation],
    ) -> tuple[Optional[tuple[int, int]], float, Optional[tuple[int, int]], float]:
        """Update sliding window and return (active_pair, active_score, best_pair, best_score)."""
        roi_obs = {tid: obs for tid, obs in observations.items() if obs.in_roi}
        for tid, obs in roi_obs.items():
            if tid not in self.first_seen_pos:
                self.first_seen_pos[tid] = (timestamp, obs.torso, obs.height)
            self.last_known_pos[tid] = (timestamp, obs.torso, obs.height)

        self.window.append((timestamp, roi_obs))
        cutoff = timestamp - self.cfg.pair_window
        while self.window and self.window[0][0] < cutoff:
            self.window.popleft()

        pair_scores = self._score_all_pairs()
        if not pair_scores:
            if self.current_pair is not None and self.current_lost_since is None:
                self.current_lost_since = timestamp
            return self.current_pair, 0.0, None, 0.0

        # Small continuity bonus if a challenger shares 1 boxer with a temporarily lost current pair
        best_pair, best_score = max(pair_scores.items(), key=lambda kv: kv[1])
        cur_score = pair_scores.get(self.current_pair, 0.0) if self.current_pair else 0.0

        # Initial lock-on when no pair is tracked yet
        if self.current_pair is None:
            if len(self.window) >= 3 or best_score >= 0.25:
                self.current_pair = best_pair
                self.current_lost_since = None
                self.pair_changes.append(
                    PairChangeEvent(
                        timestamp=timestamp,
                        frame_idx=step_idx,
                        previous_pair=None,
                        new_pair=best_pair,
                        previous_score=0.0,
                        new_score=best_score,
                        is_rotation=False,
                        reason="initial_lock",
                    )
                )
            return self.current_pair, best_score if self.current_pair else 0.0, best_pair, best_score

        # Track whether current pair is still present in current frame / window
        cur_present_now = (
            self.current_pair[0] in roi_obs or self.current_pair[1] in roi_obs
        )
        if cur_score > 0.05 or cur_present_now:
            self.current_lost_since = None
        elif self.current_lost_since is None:
            self.current_lost_since = timestamp

        # Evaluate whether challenger beats current pair significantly
        clearly_better = (
            best_pair != self.current_pair
            and best_score >= max(cur_score * self.cfg.switch_margin, cur_score + self.cfg.switch_min_delta)
        )
        current_missing_long = (
            best_pair != self.current_pair
            and cur_score < 0.05
            and self.current_lost_since is not None
            and (timestamp - self.current_lost_since) >= 0.6
        )

        if clearly_better or current_missing_long:
            if self.candidate_pair != best_pair:
                self.candidate_pair = best_pair
                self.candidate_since = timestamp

            # Shorter hysteresis only when re-acquiring a lost ID after clinch/occlusion
            is_id_reacq = self._looks_like_id_reacquisition(
                self.current_pair, best_pair, timestamp, cur_score, roi_obs
            )
            required_hold = (
                min(0.5, self.cfg.switch_duration)
                if (is_id_reacq and cur_score < 0.12)
                else self.cfg.switch_duration
            )

            assert self.candidate_since is not None
            if (timestamp - self.candidate_since) >= required_hold:
                prev_pair = self.current_pair
                self.current_pair = best_pair
                self.candidate_pair = None
                self.candidate_since = None
                self.current_lost_since = None
                self.pair_changes.append(
                    PairChangeEvent(
                        timestamp=timestamp,
                        frame_idx=step_idx,
                        previous_pair=prev_pair,
                        new_pair=best_pair,
                        previous_score=cur_score,
                        new_score=best_score,
                        is_rotation=not is_id_reacq,
                        reason="id_reacquisition" if is_id_reacq else "rotation_switch",
                    )
                )
                cur_score = best_score
        else:
            self.candidate_pair = None
            self.candidate_since = None

        return self.current_pair, cur_score, best_pair, best_score

    def _looks_like_id_reacquisition(
        self,
        old_pair: tuple[int, int],
        new_pair: tuple[int, int],
        timestamp: float,
        cur_score: float,
        roi_obs: dict[int, PersonObservation],
    ) -> bool:
        """Detect ByteTrack ID switches during clinches/occlusions vs genuine boxer rotations."""
        max_time_gap = max(self.cfg.pair_window + self.cfg.switch_duration + 1.0, 5.0)
        shared = set(old_pair) & set(new_pair)

        if len(shared) == 1:
            dropped_id = next(iter(set(old_pair) - shared))
            added_id = next(iter(set(new_pair) - shared))
            old_info = self.last_known_pos.get(dropped_id)
            new_first = self.first_seen_pos.get(added_id)
            new_last = self.last_known_pos.get(added_id)
            if old_info is None or new_last is None:
                return False

            old_t, old_pos, old_h = old_info
            _, new_pos, new_h = new_last
            avg_h = max(0.5 * (old_h + new_h), 1.0)
            dropped_missing = (dropped_id not in roi_obs) or (cur_score < 0.12)

            if dropped_missing and (timestamp - old_t) <= max_time_gap:
                # Compare against where the new ID first spawned (more accurate than current pos)
                cmp_pos = new_first[1] if new_first is not None else new_pos
                dist_spawn = float(np.hypot(cmp_pos[0] - old_pos[0], cmp_pos[1] - old_pos[1]))
                dist_now = float(np.hypot(new_pos[0] - old_pos[0], new_pos[1] - old_pos[1]))
                spawned_recently = (
                    new_first is not None and (timestamp - new_first[0]) <= max_time_gap
                )
                if min(dist_spawn, dist_now) / avg_h <= 1.8 or spawned_recently:
                    return True

            # Even if dropped_id flickered briefly, a freshly spawned ID right on top of it is an ID split
            if new_first is not None and (timestamp - new_first[0]) <= self.cfg.switch_duration + 1.5:
                dist_spawn = float(np.hypot(new_first[1][0] - old_pos[0], new_first[1][1] - old_pos[1]))
                if dist_spawn / avg_h <= 1.1:
                    return True
            return False

        # 0 shared IDs: check if both old IDs vanished and the new pair sits in the exact same fight zone
        if cur_score < 0.12 and (old_pair[0] not in roi_obs and old_pair[1] not in roi_obs):
            o0 = self.last_known_pos.get(old_pair[0])
            o1 = self.last_known_pos.get(old_pair[1])
            n0 = self.last_known_pos.get(new_pair[0])
            n1 = self.last_known_pos.get(new_pair[1])
            if o0 and o1 and n0 and n1:
                if max(timestamp - o0[0], timestamp - o1[0]) <= max_time_gap:
                    old_mid = (0.5 * (o0[1][0] + o1[1][0]), 0.5 * (o0[1][1] + o1[1][1]))
                    new_mid = (0.5 * (n0[1][0] + n1[1][0]), 0.5 * (n0[1][1] + n1[1][1]))
                    avg_h = max(0.25 * (o0[2] + o1[2] + n0[2] + n1[2]), 1.0)
                    if float(np.hypot(new_mid[0] - old_mid[0], new_mid[1] - old_mid[1])) / avg_h <= 1.8:
                        return True

        return False

    def _score_all_pairs(self) -> dict[tuple[int, int], float]:
        n_frames = len(self.window)
        if n_frames == 0:
            return {}

        # Gather per-person statistics over sliding window
        per_id_arm: dict[int, list[float]] = {}
        per_id_body: dict[int, list[float]] = {}
        per_id_edge: dict[int, list[float]] = {}
        per_id_torso: dict[int, list[tuple[float, float]]] = {}
        per_id_h: dict[int, list[float]] = {}

        for _, obs_map in self.window:
            for tid, obs in obs_map.items():
                per_id_arm.setdefault(tid, []).append(obs.arm_activity)
                per_id_body.setdefault(tid, []).append(obs.body_speed)
                per_id_edge.setdefault(tid, []).append(obs.edge_dist)
                per_id_torso.setdefault(tid, []).append(obs.torso)
                per_id_h.setdefault(tid, []).append(obs.height)

        min_frames = max(1, min(3, int(round(0.2 * n_frames))))
        active_ids = sorted(tid for tid, vals in per_id_arm.items() if len(vals) >= min_frames)
        if len(active_ids) < 2:
            return {}

        arm_norm: dict[int, float] = {}
        border_factor: dict[int, float] = {}
        mobility_norm: dict[int, float] = {}

        for tid in active_ids:
            arm_p75 = float(np.percentile(per_id_arm[tid], 75))
            body_p75 = float(np.percentile(per_id_body[tid], 75))
            a_norm = float(1.0 - np.exp(-arm_p75 / 1.15))
            b_norm = float(1.0 - np.exp(-body_p75 / 0.85))
            arm_norm[tid] = a_norm

            # Spatial footwork spread over the window (normalized by height):
            # distinguishes moving boxers from stationary waiting people gesturing/putting on gloves
            pts = np.array(per_id_torso[tid], dtype=np.float32)
            med_h = max(float(np.median(per_id_h[tid])), 1.0)
            span_px = float(np.hypot(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
            span_norm = span_px / med_h
            mob = float(1.0 - np.exp(-(0.55 * body_p75 + 0.45 * span_norm) / 0.55))
            mobility_norm[tid] = mob

            # Penalize static/stationary people leaning on ropes or standing in ring corners
            med_edge = float(np.median(per_id_edge[tid]))
            if med_edge < 0.18:
                edge_ratio = float(np.clip(med_edge / 0.18, 0.0, 1.0))
                if mob < 0.30:
                    # Stationary near ropes/corner (even if waving hands / adjusting gloves!) -> strong suppression
                    border_factor[tid] = 0.20 + 0.80 * edge_ratio
                else:
                    # Active fighters moving/battling on the ropes -> mild factor only
                    border_factor[tid] = 0.78 + 0.22 * edge_ratio
            else:
                border_factor[tid] = 1.0

        scores: dict[tuple[int, int], float] = {}

        for i in range(len(active_ids)):
            id_a = active_ids[i]
            for j in range(i + 1, len(active_ids)):
                id_b = active_ids[j]

                d_norms: list[float] = []
                facings: list[float] = []

                for _, obs_map in self.window:
                    oa = obs_map.get(id_a)
                    ob = obs_map.get(id_b)
                    if oa is None or ob is None:
                        continue

                    dx = ob.torso[0] - oa.torso[0]
                    dy = ob.torso[1] - oa.torso[1]
                    dist = float(np.hypot(dx, dy))
                    h_avg = max(0.5 * (oa.height + ob.height), 1.0)
                    d_norms.append(dist / h_avg)

                    if dist > 1e-3:
                        ux, uy = dx / dist, dy / dist
                        align_a = (
                            0.5 * (oa.facing[0] * ux + oa.facing[1] * uy + 1.0)
                            if oa.facing is not None
                            else 0.5
                        )
                        align_b = (
                            0.5 * (ob.facing[0] * (-ux) + ob.facing[1] * (-uy) + 1.0)
                            if ob.facing is not None
                            else 0.5
                        )
                        facings.append(0.5 * (align_a + align_b))
                    else:
                        facings.append(0.75)  # Clinch overlap counts as engaged

                co_count = len(d_norms)
                if co_count < min_frames:
                    continue

                co_vis = co_count / float(n_frames)
                d_med = float(np.median(d_norms))
                # Proximity score: high in sparring range [0..1.35 body heights], decays smoothly beyond
                prox_score = float(np.exp(-((max(0.0, d_med - 1.25)) / 1.65) ** 2))
                facing_score = float(np.median(facings)) if facings else 0.5

                # Require both members to exhibit boxing arm activity (discourages boxer+coach pairing)
                a_a, a_b = arm_norm[id_a], arm_norm[id_b]
                pair_arm = 0.60 * (0.5 * (a_a + a_b)) + 0.40 * min(a_a, a_b)
                pair_mob = 0.5 * (mobility_norm[id_a] + mobility_norm[id_b])
                pair_pos = float(np.sqrt(border_factor[id_a] * border_factor[id_b]))

                raw = (
                    0.44 * pair_arm
                    + 0.25 * prox_score
                    + 0.14 * facing_score
                    + 0.09 * pair_mob
                    + 0.08 * pair_pos
                )
                # Gate by activity so two static bystanders standing close don't beat active sparring
                activity_gate = 0.35 + 0.65 * min(1.0, pair_arm / 0.35)
                co_vis_factor = min(1.0, co_vis / 0.45)
                scores[(id_a, id_b)] = float(raw * activity_gate * pair_pos * co_vis_factor)

        return scores


def _score_upright_pose(model: YOLO, frame: np.ndarray, device: str, precision_kwargs: dict) -> float:
    """Score how convincingly people in `frame` stand upright (head > shoulders > hips > legs)."""
    results = model.predict(
        frame,
        classes=[0],
        conf=0.35,
        imgsz=480,
        device=device,
        verbose=False,
        **precision_kwargs,
    )
    res = results[0] if results else None
    if res is None or res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return 0.0

    confs = res.boxes.conf.cpu().numpy()
    boxes = res.boxes.xyxy.cpu().numpy()
    kpts = res.keypoints.data.cpu().numpy()

    total = 0.0
    for i in range(len(confs)):
        kp = kpts[i]
        head_y = [float(kp[j, 1]) for j in (0, 1, 2, 3, 4) if kp[j, 2] >= 0.30]
        sh_y = [float(kp[j, 1]) for j in (5, 6) if kp[j, 2] >= 0.30]
        hip_y = [float(kp[j, 1]) for j in (11, 12) if kp[j, 2] >= 0.30]
        leg_y = [float(kp[j, 1]) for j in (13, 14, 15, 16) if kp[j, 2] >= 0.30]

        checks = 0
        ok = 0
        if head_y and sh_y:
            checks += 1
            ok += int(np.mean(head_y) < np.mean(sh_y))
        if sh_y and hip_y:
            checks += 1
            ok += int(np.mean(sh_y) < np.mean(hip_y))
        if hip_y and leg_y:
            checks += 1
            ok += int(np.mean(hip_y) < np.mean(leg_y))
        if head_y and leg_y:
            checks += 1
            ok += int(np.mean(head_y) < np.mean(leg_y))
        if checks == 0:
            continue

        anat = ok / float(checks)
        bw = max(float(boxes[i, 2] - boxes[i, 0]), 1.0)
        bh = max(float(boxes[i, 3] - boxes[i, 1]), 1.0)
        aspect = 1.0 if bh >= bw * 0.90 else 0.5
        total += float(confs[i]) * (anat * anat) * aspect
    return total


def _yolo_precision_kwargs(use_half: bool) -> dict:
    """Return FP16 inference kwargs compatible with Ultralytics 8.3.x and 8.4+ without warnings."""
    if not use_half:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": "fp16"}
    except Exception:
        pass
    return {"half": True}


def detect_video_rotation(
    metadata: VideoMetadata,
    config: TrackerConfig,
    device: str,
    use_half: bool,
    sample_start: float = 0.0,
    sample_duration: Optional[float] = None,
) -> int:
    """Detect whether the video needs an extra visual CW rotation (0, 90, 180, 270) via YOLO11-Pose.

    Runs on ~6 sample frames at the very start of processing (< 2s) so upside-down or
    sideways smartphone recordings (with missing or incorrect rotation metadata) are
    corrected automatically before tracking and exporting.
    """
    mode = (config.rotate_mode or "auto").strip().lower()
    if mode != "auto":
        deg = int(mode) % 360
        if deg != 0:
            logger.info("Manual visual rotation override (--rotate): +%d deg clockwise.", deg)
        return deg

    span_start = max(0.0, float(sample_start))
    span_dur = (
        min(float(sample_duration), max(0.0, metadata.duration - span_start))
        if sample_duration is not None
        else max(0.0, metadata.duration - span_start)
    )
    if span_dur <= 1.0:
        timestamps = [span_start]
    else:
        fracs = [0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
        timestamps = [span_start + f * span_dur for f in fracs]

    samples = read_sample_frames(metadata, timestamps, max_width=640, hwaccel=use_half)
    if not samples:
        logger.warning("Could not extract sample frames for orientation detection.")
        return 0

    model = YOLO(config.model_name)
    prec = _yolo_precision_kwargs(use_half)

    scores: dict[int, float] = {}
    for cw in (0, 90, 180, 270):
        scores[cw] = float(
            sum(_score_upright_pose(model, rotate_frame_cw(fr, cw), device, prec) for fr in samples)
        )

    best_cw = max(scores, key=lambda k: scores[k])
    score_0 = scores[0]
    best_score = scores[best_cw]

    if best_cw != 0 and best_score >= max(score_0 * 1.6, score_0 + 1.0) and best_score >= 1.2:
        logger.info(
            "Auto-detected rotation: +%d deg clockwise (score %.2f vs %.2f at 0 deg) — "
            "applied to analysis and exports.",
            best_cw,
            best_score,
            score_0,
        )
        return best_cw

    logger.info(
        "Orientation verified: 0 deg (upright, score=%.2f).",
        score_0,
    )
    return 0


def analyze_video_tracks(
    metadata: VideoMetadata,
    config: TrackerConfig,
    device: str,
    use_half: bool,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    keep_keypoints_range: Optional[tuple[float, float]] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> TrackAnalysisResult:
    """Pass 1: Run YOLO11-Pose + ByteTrack on video and identify the dynamic active pair."""
    analysis_fps = metadata.fps if config.analysis_fps <= 0 else min(config.analysis_fps, metadata.fps)
    an_w, an_h = compute_even_dimensions(
        metadata.width,
        metadata.height,
        max_width=config.analysis_max_width,
    )
    scale_x = metadata.width / float(an_w)
    scale_y = metadata.height / float(an_h)

    eff_duration = (
        min(duration_sec, max(0.0, metadata.duration - start_sec))
        if duration_sec is not None
        else max(0.0, metadata.duration - start_sec)
    )
    expected_steps = max(1, int(round(eff_duration * analysis_fps)))

    logger.info(
        "Loading model %s (device=%s, imgsz=%d, analysis=%.1f fps @ %dx%d)...",
        config.model_name,
        device,
        config.imgsz,
        analysis_fps,
        an_w,
        an_h,
    )
    # Fresh YOLO instance per video guarantees clean ByteTrack state
    model = YOLO(config.model_name)
    precision_kwargs = _yolo_precision_kwargs(use_half)

    prev_states: dict[int, _PrevPoseState] = {}
    selector = DynamicPairSelector(config)
    steps: list[StepRecord] = []
    track_bboxes: dict[int, list[tuple[float, np.ndarray]]] = {}

    log_every = max(1, expected_steps // 15)

    with FFmpegFrameReader(
        video_path=metadata.path,
        out_width=an_w,
        out_height=an_h,
        target_fps=analysis_fps,
        start_sec=start_sec,
        duration_sec=duration_sec,
        hwaccel=use_half,
        codec_name=metadata.codec_name,
        rotation=metadata.rotation,
        extra_rotation_cw=metadata.extra_rotation_cw,
    ) as reader:
        for step_idx, timestamp, frame in reader:
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=config.conf_threshold,
                imgsz=config.imgsz,
                device=device,
                verbose=False,
                **precision_kwargs,
            )

            observations: dict[int, PersonObservation] = {}
            res = results[0] if results else None
            boxes = res.boxes if res is not None else None
            keypoints_obj = res.keypoints if res is not None else None

            if boxes is not None and boxes.id is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                id_arr = boxes.id.int().cpu().numpy()
                kpts_arr = (
                    keypoints_obj.data.cpu().numpy()
                    if (keypoints_obj is not None and keypoints_obj.data is not None)
                    else None
                )

                store_kpts = (
                    keep_keypoints_range is not None
                    and keep_keypoints_range[0] <= timestamp <= keep_keypoints_range[1]
                )

                for idx in range(len(id_arr)):
                    tid = int(id_arr[idx])
                    raw_box = xyxy_arr[idx]
                    bbox = np.array(
                        [
                            raw_box[0] * scale_x,
                            raw_box[1] * scale_y,
                            raw_box[2] * scale_x,
                            raw_box[3] * scale_y,
                        ],
                        dtype=np.float32,
                    )
                    h = max(float(bbox[3] - bbox[1]), 1.0)

                    kpts: Optional[np.ndarray] = None
                    if kpts_arr is not None and idx < len(kpts_arr):
                        kpts = kpts_arr[idx].astype(np.float32).copy()
                        kpts[:, 0] *= scale_x
                        kpts[:, 1] *= scale_y

                    anchor = _extract_anchor_point(bbox, kpts, config.kpt_conf_threshold)
                    if config.roi is not None:
                        in_roi = config.roi.contains_point(
                            anchor[0], anchor[1], metadata.width, metadata.height
                        )
                        edge_dist = (
                            config.roi.normalized_edge_distance(
                                anchor[0], anchor[1], metadata.width, metadata.height
                            )
                            if in_roi
                            else 0.0
                        )
                    else:
                        in_roi = True
                        rx = float(np.clip(anchor[0] / metadata.width, 0.0, 1.0))
                        ry = float(np.clip(anchor[1] / metadata.height, 0.0, 1.0))
                        edge_dist = min(rx, 1.0 - rx, ry, 1.0 - ry)

                    torso = _extract_torso_center(bbox, kpts, config.kpt_conf_threshold)
                    facing = _extract_facing_vector(kpts, torso, config.kpt_conf_threshold)

                    # Extract upper-limb keypoints for arm motor activity
                    rel_joints: dict[int, tuple[float, float]] = {}
                    abs_joints: dict[int, tuple[float, float]] = {}
                    if kpts is not None:
                        for j in (KPT_L_ELBOW, KPT_R_ELBOW, KPT_L_WRIST, KPT_R_WRIST):
                            if kpts[j, 2] >= config.kpt_conf_threshold:
                                jx, jy = float(kpts[j, 0]), float(kpts[j, 1])
                                abs_joints[j] = (jx, jy)
                                rel_joints[j] = ((jx - torso[0]) / h, (jy - torso[1]) / h)

                    arm_activity = 0.0
                    body_speed = 0.0
                    prev = prev_states.get(tid)
                    if prev is not None:
                        dt = timestamp - prev.timestamp
                        if 0.005 < dt <= 0.45:
                            body_disp = float(
                                np.hypot(torso[0] - prev.torso[0], torso[1] - prev.torso[1])
                            )
                            body_speed = min(body_disp / (h * dt), 4.0)

                            rel_weighted = 0.0
                            abs_weighted = 0.0
                            w_total = 0.0
                            for j, weight in (
                                (KPT_L_WRIST, 0.35),
                                (KPT_R_WRIST, 0.35),
                                (KPT_L_ELBOW, 0.15),
                                (KPT_R_ELBOW, 0.15),
                            ):
                                if j in rel_joints and j in prev.rel_joints:
                                    r_cur = rel_joints[j]
                                    r_prv = prev.rel_joints[j]
                                    r_spd = min(
                                        float(np.hypot(r_cur[0] - r_prv[0], r_cur[1] - r_prv[1])) / dt,
                                        6.0,
                                    )
                                    a_cur = abs_joints[j]
                                    a_prv = prev.abs_joints[j]
                                    a_spd = min(
                                        float(np.hypot(a_cur[0] - a_prv[0], a_cur[1] - a_prv[1]))
                                        / (h * dt),
                                        8.0,
                                    )
                                    rel_weighted += weight * r_spd
                                    abs_weighted += weight * a_spd
                                    w_total += weight

                            if w_total > 0.0:
                                arm_activity = 0.75 * (rel_weighted / w_total) + 0.25 * (
                                    abs_weighted / w_total
                                )
                            else:
                                # Fallback when arms temporarily occluded: mild fraction of body speed
                                arm_activity = 0.35 * body_speed

                    l_wrist = abs_joints.get(KPT_L_WRIST)
                    r_wrist = abs_joints.get(KPT_R_WRIST)
                    vis_wrists = [w for w in (l_wrist, r_wrist) if w is not None]
                    if vis_wrists:
                        # Raised boxing guard / punching posture: wrists at or above mid-torso
                        guard_up = sum(1 for (_, wy) in vis_wrists if wy <= torso[1] + 0.14 * h)
                        guard_ratio = float(guard_up) / float(len(vis_wrists))
                    else:
                        guard_ratio = 0.5

                    prev_states[tid] = _PrevPoseState(timestamp, torso, rel_joints, abs_joints)
                    observations[tid] = PersonObservation(
                        track_id=tid,
                        bbox=bbox,
                        torso=torso,
                        height=h,
                        in_roi=in_roi,
                        edge_dist=edge_dist,
                        arm_activity=arm_activity,
                        body_speed=body_speed,
                        facing=facing,
                        wrists=(l_wrist, r_wrist),
                        guard_ratio=guard_ratio,
                        keypoints=kpts if store_kpts else None,
                    )
                    track_bboxes.setdefault(tid, []).append((timestamp, bbox))

            active_pair, active_score, best_pair, best_score = selector.update(
                step_idx, timestamp, observations
            )
            steps.append(
                StepRecord(
                    step_idx=step_idx,
                    timestamp=timestamp,
                    observations=observations,
                    active_pair=active_pair,
                    active_score=active_score,
                    best_pair=best_pair,
                    best_score=best_score,
                )
            )

            if progress_cb is not None:
                progress_cb(min(1.0, (step_idx + 1) / expected_steps))

            if (step_idx + 1) % log_every == 0 or step_idx == 0:
                pct = min(100.0, 100.0 * (step_idx + 1) / expected_steps)
                logger.info(
                    "Analysis: %5.1f%% (t=%.1fs / %.1fs) | people=%d | active pair=%s (score=%.2f)",
                    pct,
                    timestamp,
                    start_sec + eff_duration,
                    len(observations),
                    active_pair,
                    active_score,
                )

    end_sec = steps[-1].timestamp if steps else start_sec
    logger.info(
        "Analysis complete: %d steps, %d pair changes (%d rotations).",
        len(steps),
        len(selector.pair_changes),
        sum(1 for e in selector.pair_changes if e.is_rotation),
    )
    return TrackAnalysisResult(
        metadata=metadata,
        analysis_fps=analysis_fps,
        start_sec=start_sec,
        end_sec=end_sec,
        steps=steps,
        pair_changes=selector.pair_changes,
        track_bboxes=track_bboxes,
    )


def _interpolate_track_box(
    samples_t: np.ndarray,
    samples_box: np.ndarray,
    query_t: float,
    max_gap: float,
) -> Optional[np.ndarray]:
    """Interpolate a track's bounding box across clinch/occlusion gaps, or hold last valid box."""
    if len(samples_t) == 0:
        return None
    idx = int(np.searchsorted(samples_t, query_t))

    if idx == 0:
        if (samples_t[0] - query_t) <= max_gap:
            return samples_box[0]
        return None

    if idx >= len(samples_t):
        if (query_t - samples_t[-1]) <= max_gap * 1.5:
            return samples_box[-1]
        return None

    t_left = float(samples_t[idx - 1])
    t_right = float(samples_t[idx])
    gap = t_right - t_left

    if gap <= max_gap and gap > 1e-6:
        alpha = (query_t - t_left) / gap
        return (1.0 - alpha) * samples_box[idx - 1] + alpha * samples_box[idx]

    # Too wide for smooth interpolation -> hold whichever side is within tolerance
    if (query_t - t_left) <= max_gap * 1.5:
        return samples_box[idx - 1]
    if (t_right - query_t) <= max_gap:
        return samples_box[idx]
    return None


def build_active_union_boxes(
    analysis: TrackAnalysisResult,
    frame_timestamps: np.ndarray,
    config: TrackerConfig,
) -> tuple[np.ndarray, list[Optional[tuple[int, int]]]]:
    """Produce per-frame union bounding boxes [N, 4] of the active pair with occlusion interpolation."""
    n_frames = len(frame_timestamps)
    w, h = float(analysis.metadata.width), float(analysis.metadata.height)

    if config.roi is not None:
        rx1, ry1, rx2, ry2 = config.roi.bounding_rect(
            analysis.metadata.width, analysis.metadata.height
        )
        fallback_box = np.array([rx1, ry1, rx2, ry2], dtype=np.float32)
    else:
        fallback_box = np.array([0.0, 0.0, w, h], dtype=np.float32)

    if not analysis.steps:
        return np.tile(fallback_box, (n_frames, 1)), [None] * n_frames

    step_times = np.array([s.timestamp for s in analysis.steps], dtype=np.float64)

    # Pre-convert per-track bounding box timelines into numpy arrays for fast searchsorted
    track_arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for tid, items in analysis.track_bboxes.items():
        ts = np.array([it[0] for it in items], dtype=np.float64)
        bs = np.stack([it[1] for it in items], axis=0).astype(np.float32)
        track_arrays[tid] = (ts, bs)

    union_boxes = np.empty((n_frames, 4), dtype=np.float32)
    frame_pairs: list[Optional[tuple[int, int]]] = [None] * n_frames
    last_valid_union = fallback_box.copy()
    has_seen_valid = False
    first_valid_idx: Optional[int] = None

    for i, t in enumerate(frame_timestamps):
        # Nearest analysis step for active pair assignment
        pos = int(np.searchsorted(step_times, t))
        if pos <= 0:
            step = analysis.steps[0]
        elif pos >= len(analysis.steps):
            step = analysis.steps[-1]
        else:
            step = (
                analysis.steps[pos - 1]
                if (t - step_times[pos - 1]) <= (step_times[pos] - t)
                else analysis.steps[pos]
            )

        pair = step.active_pair
        frame_pairs[i] = pair

        if pair is not None:
            id_a, id_b = pair
            box_a = (
                _interpolate_track_box(
                    track_arrays[id_a][0], track_arrays[id_a][1], float(t), config.max_interp_gap
                )
                if id_a in track_arrays
                else None
            )
            box_b = (
                _interpolate_track_box(
                    track_arrays[id_b][0], track_arrays[id_b][1], float(t), config.max_interp_gap
                )
                if id_b in track_arrays
                else None
            )

            if box_a is not None and box_b is not None:
                ubox = np.array(
                    [
                        min(box_a[0], box_b[0]),
                        min(box_a[1], box_b[1]),
                        max(box_a[2], box_b[2]),
                        max(box_a[3], box_b[3]),
                    ],
                    dtype=np.float32,
                )
                last_valid_union = ubox
                has_seen_valid = True
                if first_valid_idx is None:
                    first_valid_idx = i
                union_boxes[i] = ubox
                continue

            # One boxer temporarily hidden in clinch -> hold union centered around visible boxer + last union size
            vis_box = box_a if box_a is not None else box_b
            if vis_box is not None:
                if has_seen_valid:
                    lw = max(float(last_valid_union[2] - last_valid_union[0]), float(vis_box[2] - vis_box[0]))
                    lh = max(float(last_valid_union[3] - last_valid_union[1]), float(vis_box[3] - vis_box[1]))
                    vcx = 0.5 * float(vis_box[0] + vis_box[2])
                    vcy = 0.5 * float(vis_box[1] + vis_box[3])
                    ubox = np.array(
                        [vcx - 0.5 * lw, vcy - 0.5 * lh, vcx + 0.5 * lw, vcy + 0.5 * lh],
                        dtype=np.float32,
                    )
                else:
                    ubox = vis_box.copy()
                last_valid_union = ubox
                has_seen_valid = True
                if first_valid_idx is None:
                    first_valid_idx = i
                union_boxes[i] = ubox
                continue

        union_boxes[i] = last_valid_union

    # Back-fill initial frames before first pair lock so the camera starts cleanly on the ring/pair
    if first_valid_idx is not None and first_valid_idx > 0:
        union_boxes[:first_valid_idx] = union_boxes[first_valid_idx]

    return union_boxes, frame_pairs


def save_analysis_cache(
    analysis: TrackAnalysisResult,
    cache_path: Path,
    meta_tag: Optional[dict] = None,
) -> Path:
    """Persist compact Pass-1 tracking result (without keypoints) for instant highlight re-tuning."""
    import gzip
    import pickle

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip heavy per-frame keypoints before saving so cache stays compact (~2-5 MB)
    compact_steps: list[StepRecord] = []
    for s in analysis.steps:
        compact_obs = {
            tid: PersonObservation(
                track_id=o.track_id,
                bbox=o.bbox,
                torso=o.torso,
                height=o.height,
                in_roi=o.in_roi,
                edge_dist=o.edge_dist,
                arm_activity=o.arm_activity,
                body_speed=o.body_speed,
                facing=o.facing,
                wrists=getattr(o, "wrists", (None, None)),
                guard_ratio=getattr(o, "guard_ratio", 0.5),
                keypoints=None,
            )
            for tid, o in s.observations.items()
        }
        compact_steps.append(
            StepRecord(
                step_idx=s.step_idx,
                timestamp=s.timestamp,
                observations=compact_obs,
                active_pair=s.active_pair,
                active_score=s.active_score,
                best_pair=s.best_pair,
                best_score=s.best_score,
            )
        )

    compact_result = TrackAnalysisResult(
        metadata=analysis.metadata,
        analysis_fps=analysis.analysis_fps,
        start_sec=analysis.start_sec,
        end_sec=analysis.end_sec,
        steps=compact_steps,
        pair_changes=analysis.pair_changes,
        track_bboxes=analysis.track_bboxes,
    )
    payload = {"version": 1, "meta": meta_tag or {}, "analysis": compact_result}
    tmp_path = cache_path.with_suffix(".tmp")
    with gzip.open(tmp_path, "wb", compresslevel=4) as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(cache_path)
    return cache_path


def load_analysis_cache(cache_path: Path) -> tuple[TrackAnalysisResult, dict]:
    """Load a previously saved Pass-1 TrackAnalysisResult from gzipped cache."""
    import gzip
    import pickle

    with gzip.open(cache_path, "rb") as fh:
        payload = pickle.load(fh)
    if not isinstance(payload, dict) or "analysis" not in payload:
        raise ValueError(f"Invalid analysis cache: {cache_path}")
    return payload["analysis"], dict(payload.get("meta") or {})
