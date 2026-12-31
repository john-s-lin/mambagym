# mambagym

Comparing **DenoMamba** (`arXiv:2409.13094`) and **RED-CNN** (`arXiv:1702.00288`) for low-dose CT (LDCT) denoising across **JAX** and **PyTorch**, focusing on denoising quality (PSNR, SSIM, RMSE) and training efficiency (time-to-accuracy and epochs-to-convergence).

See [`docs/architecture.md`](./docs/architecture.md) for the full experimental design, model parity invariants, and system diagrams.

## Project Layout

Each space is a standalone `uv` project with its own `pyproject.toml`, `uv.lock`, and `.venv` so PyTorch and JAX never collide on CUDA/transitive dependencies:

```text
mambagym/
├── flake.nix                  # Pins Python 3.14, uv, ruff, ty (+ Linux manylinux libs)
├── core/                      # mambagym-core: data pipeline, preprocessing, config, eval
├── backends/
│   ├── torch/                 # mambagym-torch: PyTorch models & training loop
│   └── jax/                   # mambagym-jax: JAX/Flax/Optax models & training loop
└── docs/
```

## Environment Setup

Dependencies are managed with **`uv run`** inside a **Nix dev shell** (`flake.nix`) targeting **Python 3.14**:

```bash
# Enter the toolchain shell (pins python314, uv, ruff, ty; no eager venv activation)
nix develop

# Run commands in any hermetic project directly:
uv run --project core pytest
uv run --project core mambagym-download --dry-run
uv run --project backends/torch python -c "import torch; print(torch.__version__)"
uv run --project backends/jax python -c "import jax; print(jax.__version__)"

# Or enter a project-scoped shell (sets UV_PROJECT automatically):
nix develop .#core   # then: uv run pytest
nix develop .#torch  # then: uv run python ...
nix develop .#jax    # then: uv run python ...

# On Linux GPU / TPU hosts, select the JAX accelerator extra:
uv run --project backends/jax --extra cuda13 python ...
# uv run --project backends/jax --extra cuda12 python ...
# uv run --project backends/jax --extra tpu python ...

# Optional: install mamba-ssm into the torch backend on CUDA hosts
uv pip install --python backends/torch/.venv/bin/python --no-build-isolation mamba-ssm
```

## Compute & Data Notes

- **Target hardware:** Portable single-GPU instances with 16–24 GB VRAM (e.g., RTX 4090 / 3090 / A4500 on RunPod, Vast.ai, Lambda, or Colab/Kaggle).
- **Dataset warning:** The raw Kaggle LDCT archive (`andrewmvd/ct-low-dose-reconstruction`) is **100+ GB**. Do **not** download raw files to a local machine; run `uv run --project core mambagym-download` directly on a cloud GPU volume (streams to disk with `Range` resume, checks free space, refuses macOS by default, prunes the `.zip` after extraction, and supports `--dry-run` / `--filter`).
- **Cloud storage & local smoke tests:** Preprocess once in the cloud to a compact compressed **HDF5 (`.h5`)** store (~2–10 GB) + frozen split manifest stored in **Cloudflare R2** (alongside spot-GPU checkpoints/logs), and pull onto rented GPU NVMe (optionally unpacking to `mmap`-able per-patient `.npy` files for training). Run Tier 0 local smoke tests on macOS with synthetic `256 × 256` tensors (or an optional ~10–20 MB gitignored fixture).

## Optional Legacy Cluster Docs

Slurm is no longer a primary requirement for `mambagym`, but legacy reference guides for remote SSH and Slurm clusters remain in:
- [`docs/remote_dev.md`](./docs/remote_dev.md)
- [`docs/slurm.md`](./docs/slurm.md)
