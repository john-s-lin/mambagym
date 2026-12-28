# mambagym

Comparing **DenoMamba** (`arXiv:2409.13094`) and **RED-CNN** (`arXiv:1702.00288`) for low-dose CT (LDCT) denoising across **JAX** and **PyTorch**, focusing on denoising quality (PSNR, SSIM, RMSE) and training efficiency (time-to-accuracy and epochs-to-convergence).

See [`docs/architecture.md`](./docs/architecture.md) for the full experimental design, model parity invariants, and system diagrams.

## Environment Setup

Dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`) on **Python 3.14**, with an optional Nix development shell (`flake.nix`):

```bash
# With Nix (any architecture)
nix develop

# Or directly with uv (local CPU / macOS dev)
uv sync
source .venv/bin/activate

# On Linux GPU / TPU hosts, select the accelerator extra:
uv sync --extra cuda13   # matches PyTorch's bundled CUDA 13 on Linux
# uv sync --extra cuda12
# uv sync --extra tpu

# Optional: install mamba-ssm on CUDA hosts (built/installed against host CUDA + PyTorch)
uv pip install --no-build-isolation mamba-ssm
```

## Compute & Data Notes

- **Target hardware:** Portable single-GPU instances with 16–24 GB VRAM (e.g., RTX 4090 / 3090 / A4500 on RunPod, Vast.ai, Lambda, or Colab/Kaggle).
- **Dataset warning:** The raw Kaggle LDCT archive (`andrewmvd/ct-low-dose-reconstruction`) is **100+ GB**. Do **not** download raw files to a local machine; run `python src/download_data.py` directly on a cloud GPU volume (streams to disk with `Range` resume, checks free space, refuses macOS by default, prunes the `.zip` after extraction, and supports `--dry-run` / `--filter`).
- **Cloud storage & local smoke tests:** Preprocess once in the cloud to a compact compressed **HDF5 (`.h5`)** store (~2–10 GB) + frozen split manifest stored in **Cloudflare R2** (alongside spot-GPU checkpoints/logs), and pull onto rented GPU NVMe (optionally unpacking to `mmap`-able per-patient `.npy` files for training). Run Tier 0 local smoke tests on macOS with synthetic `256 × 256` tensors (or an optional ~10–20 MB gitignored fixture).

## Optional Legacy Cluster Docs

Slurm is no longer a primary requirement for `mambagym`, but legacy reference guides for remote SSH and Slurm clusters remain in:
- [`docs/remote_dev.md`](./docs/remote_dev.md)
- [`docs/slurm.md`](./docs/slurm.md)
