# Contributing

Thank you for your interest in **clavel**!

## Reporting Bugs & Requesting Features
- Open a GitHub Issue describing the bug or proposal clearly.
- For tracking or highlight issues, please include:
  - the exact CLI command executed,
  - source video properties (resolution, codec, fps, number of people in the ring),
  - your environment (Linux distro, CUDA/ROCm GPU or CPU, Python and FFmpeg versions).

## Submitting a Pull Request
1. Fork the repository and create a dedicated branch (`git checkout -b feat/my-feature`).
2. Set up the local virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```
3. Run sanity checks before opening the PR:
   ```bash
   python -m py_compile clavel/*.py
   clavel --help
   clavel status
   ```
4. Make sure no video files, `.pt` model weights, or `output/` folders are included in your commits.
5. Open a clear Pull Request explaining your changes.
