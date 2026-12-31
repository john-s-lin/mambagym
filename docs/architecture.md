# Architecture & Experimental Design

## 1. Research Objectives

- **Primary — Denoising Performance:** Compare image-domain low-dose CT (LDCT) denoising quality of **DenoMamba** (`arXiv:2409.13094`) against **RED-CNN** (`arXiv:1702.00288`) on 25%-dose Mayo Clinic CT scans.
- **Secondary — Training Efficiency:** Compare **Time-to-Accuracy** (wall-clock training time vs. validation PSNR/SSIM) and **Epochs-to-Convergence** across a 2×2 matrix: `{RED-CNN, DenoMamba}` × `{PyTorch, JAX}`, with each framework implemented at idiomatic peak.
- **Out of Scope (Phase 1):** Fixed-point / ADMM / Plug-and-Play methods, raw hardware-throughput benchmarks, and multi-node or AMD ROCm cluster runs. (GPU vs. TPU portability via JAX / `TorchTPU` is kept open as a future stretch goal.)

## 2. Compute & Portability Envelope

- **Target hardware:** Single 16–24 GB NVIDIA GPU (e.g., RTX 4090 / 3090 / A4500 / L4 on RunPod, Vast.ai, Lambda, Colab/Kaggle, or Slurm if available). The DenoMamba paper trained on a single RTX 3090 (24 GB).
- **Portability rules:**
  - No cluster-specific lock-in (data paths and output directories configured via CLI/env).
  - No hardcoded `.cuda()` assumptions in PyTorch; isolate the PyTorch SSM scan behind a thin interface so pure-PyTorch or `TorchTPU` backends remain swappable later.
- **Environment:** Three standalone, hermetic `uv` projects—`core/` (`mambagym-core`), `backends/torch/` (`mambagym-torch`), and `backends/jax/` (`mambagym-jax`)—each with its own `pyproject.toml`, `uv.lock`, and `.venv` (with both backends referencing `../../core` as an editable source). Managed via a Nix dev shell (`flake.nix`) targeting **Python 3.14 (`>=3.14,<3.15`)** with `uv run` (`nix develop` + `uv run --project ...`, or `nix develop .#{core,torch,jax}`). Accelerator extras for JAX are Linux-only (`--extra cuda13`, `--extra cuda12`, or `--extra tpu`), while PyTorch bundles CUDA 13 on Linux and `mamba-ssm` (if used instead of a Triton scan) is installed separately into `backends/torch/.venv` on CUDA hosts.

## 3. Data Pipeline & Split Contract (Shared, Offline)

- **Source:** Kaggle `andrewmvd/ct-low-dose-reconstruction` (10 Mayo Clinic patients, paired Quarter-Dose 25% vs. Full-Dose 100%, 1 mm & 3 mm slice thicknesses, B30 & D45 kernels — matching DenoMamba Table III).
- **Data safety rule (100+ GB raw archive):**
  - **Never download raw files to a local machine.**
  - Use `uv run --project core mambagym-download` (`core/src/mambagym_core/download_data.py`) directly on a cloud GPU volume (or the Kaggle CLI / Notebooks for metadata inspection). It streams chunks to disk (`.zip.part` with HTTP `Range` resume), refuses macOS by default unless `--allow-local` is passed, checks free disk space (`--min-free-gb` + probed `Content-Length`), supports `--dry-run` and `--filter GLOB` (for Tier 1 subset extraction), validates against zip-slip/symlinks, and prunes the `.zip` archive after successful extraction by default (`--keep-archive` to retain).
  - Preprocess and resize to `256 × 256` once on an ephemeral cloud host (either a Kaggle Notebook with `/kaggle/input/` attached or a cheap cloud pod with ~250 GB scratch disk), save the compact compressed `.h5` store, and prune raw extracted files.
- **Offline preprocessing & storage contract (Cloudflare R2 + HDF5):**
  - Decode DICOM slices to **raw Hounsfield Units (HU)** → resize to `256 × 256` → store raw HU (`int16` or `float32`) in a **compressed HDF5 (`.h5`) archive** (~2–10 GB total, organized by `patient_id/{ldct,ndct}` with embedded preprocessing metadata) + frozen JSON manifest (`manifest.json`) for a **patient-level split** across the 10 patients (e.g., 7 train / 1 val / 2 test, zero subject overlap).
  - Apply a **fixed HU window** (`[-1000, 1000]` HU clipped and linearly scaled to `[0, 1]`, applied identically to LDCT and NDCT) **on the fly in the dataloader** (configurable via CLI/config), preserving physical attenuation scale across slices and keeping the 100+ GB DICOM → `.h5` conversion strictly one-time even if windowing settings change later.
  - Store the compressed `.h5` dataset, `manifest.json`, and spot-GPU run artifacts (per-epoch checkpoints, append-only logs) in **Cloudflare R2** (`r2://mambagym/datasets/` and `r2://mambagym/runs/<run_id>/`) for $0 egress and provider-agnostic portability across RunPod, Vast.ai, Lambda, Colab, or Slurm.
  - **Training-time I/O on GPU instances:** Pull the `.h5` file from R2 to local NVMe. Either read via `h5py` (opening the handle lazily per `DataLoader` worker) or unpack once to per-patient stacked `.npy` files (`{patient}_{ldct,ndct}.npy`) for fork-safe, zero-copy `np.load(..., mmap_mode="r")` reads across PyTorch and JAX.
- **Local smoke-test data (macOS / CPU):**
  - Run Tier 0 smoke tests locally using **synthetic `256 × 256` pairs** (0 MB external data). Optionally pull a tiny gitignored real-slice fixture (~10–20 MB, 16–32 slices from 1 patient, `data/smoke/smoke_fixture.h5`) from R2 for visual and normalization sanity checks.
- **Invariant:** PyTorch and JAX read the exact same preprocessed arrays and split manifest.

## 4. Model Specifications & Parity Invariants

### RED-CNN (Baseline)
- 10-layer conv/deconv residual encoder-decoder, Gaussian weight init $\mathcal{N}(0, 0.01^2)$ (~1.85M params).

### DenoMamba (Clean Paper-Faithful Specification)
- **Macro hourglass:** $K = 4$ encoder-decoder stages; block counts $E = [4, 6, 6, 8]$, $D = [6, 6, 4, 2]$ (42 FuseSSM blocks total).
- **Channels & global residual:** Symmetric channels — Encoder `[48, 96, 192, 384]`, Decoder `[192, 96, 48, 48]`; input stem `Conv3x3(1 → 48)`, output head `Conv3x3(48 → 1)` with global residual `out + x_in`.
- **Resampling & skips:** `Down(·)` = `Conv3x3(C → C//2) + PixelUnshuffle(2)` and `Up(·)` = `Conv3x3(C → 2C) + PixelShuffle(2)` (halving/doubling spatial resolution at stages 1–3; input $H, W$ must be divisible by $8p$, satisfied by `256 × 256` with $p = 8$). Additive encoder-decoder skips: `Up(x_dec) + x_enc`, with final full-res refinement stage ($D_4 = 2$).
- **FuseSSM block:** Three parallel pathways `{SpatialSSM(z_in), ChannelSSM(z_in), Identity(z_in)}` (single pre-norm per SSM branch, no dead `project_out` layer) concatenated to $3C'$ channels and fused via **CFM**: `Conv1x1(z_pool) + Conv3x3(Conv3x3(z_pool))` back to $C'$.
- **SpatialSSM:** `LayerNorm` pre-norm → 1-way Mamba raster scan over spatial tokens $(B, H'W', C')$ with state expansion $N = 16$, local conv width `d_conv = 4`, block expansion $\alpha = 2$.
- **ChannelSSM:** `LayerNorm` pre-norm → non-overlapping $(p \times p)$ patching ($p = 8$, dividing `256, 128, 64, 32` cleanly at all 4 scales), reshaping $(B, C', H', W') \to (B \cdot \frac{H'W'}{p^2}, C', p^2)$ so the SSM scans genuinely across the $C'$ channel sequence with token dim $p^2 = 64$ ($N = 16$, `d_conv = 4`, $\alpha = 2$) → reshape back to $(B, C', H', W')$ → **GDFN** gated depthwise-conv FFN (`Conv1x1 → DWConv3x3 → GELU gate → Conv1x1`, expansion `2.66`) with residual `+ x_2`.
- **Parameter count:** Differs slightly from the reference repo's `112.62M` (which included an unreachable `ChannelSSM` transpose, duplicate LayerNorms, dead `project_out` weights, and an asymmetric `96`-channel decoder level 1). The exact clean parameter count is recorded on first build and enforced identically across PyTorch and JAX.

### Mandatory Parity Gate (Before Training)
1. **Exact parameter count match** between PyTorch and JAX for both RED-CNN and DenoMamba.
2. **Forward-pass equivalence:** Export one weight set and dummy `256 × 256` input/output across the isolated backend environments (`backends/torch` ↔ `backends/jax`) and assert matching outputs in `fp32`.

## 5. Training & Timing Protocol

- **Matched hyperparameters (paper protocol):**
  - Optimizer: Adam ($\beta_1 = 0.5$, $\beta_2 = 0.999$ — explicitly override the `0.9` default in both PyTorch and Optax).
  - LR schedule: initial $1 \times 10^{-4}$, halved every 30 epochs ($\gamma = 0.5$ at epochs 30, 60, 90), 100 epochs total.
  - Loss, clipping & batching: `L1Loss`, global gradient-norm clipping (`max_norm = 1.0`), no data augmentation in Phase 1, and matched `batch_size` tuned for 16–24 GB VRAM across PyTorch and JAX.
- **Framework idiomatic peak:**
  - **PyTorch:** `bf16` AMP, `torch.compile`, pinned-memory multi-worker `DataLoader`, `mamba-ssm` CUDA kernels (behind an isolated scan seam).
  - **JAX:** `@jax.jit`, `bf16`, `jax.lax.associative_scan`, async host-to-device prefetching.
- **Timing & resumability discipline:**
  - Synchronize device (`torch.cuda.synchronize()` / `jax.block_until_ready()`) around all timed intervals.
  - Log **compile/warmup time** separately from **steady-state training wall-clock time**.
  - Exclude validation and checkpoint I/O from the training clock.
  - Write append-only per-epoch logs (`epoch, train_wall_sec, train_loss, val_psnr, val_ssim, val_rmse`) and per-epoch checkpoints so preempted spot-GPU jobs resume cleanly.

## 6. Evaluation Suite (Shared, NumPy / SciPy)

- **Quantitative:** PSNR (dB), SSIM (%), RMSE (%) computed with fixed `data_range = 1.0` on the `[-1000, 1000]` HU → `[0, 1]` windowed slices, plus **Wilcoxon signed-rank test ($p < 0.05$)** across test slices (`scipy.stats.wilcoxon`).
- **Paper reference targets (25%-dose Mayo, Table III):**
  - RED-CNN: `42.19 ± 3.03 dB` PSNR, `96.91 ± 1.65%` SSIM, `8.46 ± 0.32%` RMSE.
  - DenoMamba: `42.69 ± 2.85 dB` PSNR, `97.07 ± 1.74%` SSIM, `8.00 ± 0.33%` RMSE.
- **Qualitative:** Zoomed-in ROI crops and residual error maps (`|denoised - ndct|`) to inspect edge preservation vs. over-smoothing.
- **Efficiency curves:** Validation PSNR/SSIM vs. **Epoch** and vs. **Wall-Clock Training Time**, plus Time-to-Accuracy at fixed PSNR milestones.

## 7. 3-Tier Validation Ladder

- **Tier 0 — Smoke (<10s, Local macOS / CPU):** Tiny config (`E = D = [1, 1, 1, 1]`) on synthetic `256 × 256` tensors (or optional ~10–20 MB `smoke_fixture.h5`), 1-batch overfit + PyTorch/JAX forward-parity check.
- **Tier 1 — Dev (~2–5 min, Cloud GPU):** 1–2 patients pulled from R2, full model shapes, verify `256 × 256` VRAM fit on 16–24 GB GPU, checkpoint resume, and log schema.
- **Tier 2 — Full (Cloud GPU):** 100-epoch runs across all 4 cells of the `{RED-CNN, DenoMamba}` × `{PyTorch, JAX}` matrix, syncing checkpoints and logs to R2.

---

## 8. Component Diagrams

### System & Experiment Pipeline

```mermaid
flowchart TD
    subgraph DATA["1. Shared Data Layer (Offline, Cloud Volume Only)"]
        RAW["Kaggle LDCT Dataset\n(10 Mayo Patients, 100+ GB Raw)"]
        PREP["Decode Raw HU, Resize (256x256)\n+ Compress .h5 + Prune Raw"]
        STORE["Compressed HDF5 Store (.h5)\n(Cloudflare R2; Optional NVMe .npy Unpack)"]
        SPLIT["Frozen Patient-Level Split Manifest\n(Train / Val / Test — Zero Overlap)"]
        RAW --> PREP --> STORE
        PREP --> SPLIT
    end

    subgraph CFG["2. Shared Config & Validation Ladder"]
        EXP["Unified Experiment Config\n(Adam β1=0.5, LR=1e-4, StepLR /30, 100 ep)"]
        LADDER["3-Tier Ladder\nSmoke (1-batch) -> Dev (1-2 pts) -> Full"]
        PARITY["Parity Gate\nExact Param Count + fp32 Forward Match"]
        EXP --> LADDER
    end

    subgraph TRAIN["3. Framework Training Tracks (Idiomatic Peak)"]
        subgraph PT["PyTorch Track"]
            PT_MOD["RED-CNN & DenoMamba\n(mamba-ssm CUDA / Scan Seam)"]
            PT_LOOP["Train Loop\n(bf16 AMP + torch.compile + Sync Timer)"]
            PT_MOD --> PT_LOOP
        end

        subgraph JX["JAX Track"]
            JX_MOD["RED-CNN & DenoMamba\n(jax.lax.associative_scan)"]
            JX_LOOP["Train Loop\n(bf16 + @jax.jit + Async Prefetch + Sync Timer)"]
            JX_MOD --> JX_LOOP
        end
    end

    subgraph ART["4. Artifacts & Resumability"]
        CKPT["Per-Epoch Checkpoints\n(Spot-GPU Resumable, Synced to R2)"]
        LOGS["Unified Append-Only Run Logs\n(epoch, train_wall_sec, loss, val metrics)"]
        PREDS["Test-Set Denoised Predictions\n(NumPy Arrays)"]
    end

    subgraph EVAL["5. Shared Evaluation Suite (NumPy / SciPy)"]
        METRICS["Quantitative Metrics\nPSNR, SSIM, RMSE + Wilcoxon (p < 0.05)"]
        QUAL["Qualitative Visuals\nZoomed ROIs + Residual Maps"]
        CURVES["Efficiency Curves\nTime-to-Accuracy & Epochs-to-Convergence"]
    end

    STORE --> PT_LOOP
    STORE --> JX_LOOP
    SPLIT --> PT_LOOP
    SPLIT --> JX_LOOP
    LADDER --> PT_LOOP
    LADDER --> JX_LOOP
    PT_MOD -.-> PARITY
    JX_MOD -.-> PARITY

    PT_LOOP --> CKPT
    PT_LOOP --> LOGS
    PT_LOOP --> PREDS
    JX_LOOP --> CKPT
    JX_LOOP --> LOGS
    JX_LOOP --> PREDS

    PREDS --> METRICS
    PREDS --> QUAL
    LOGS --> CURVES
```

### DenoMamba Hourglass & FuseSSM Internals

```mermaid
flowchart LR
    subgraph HOURGLASS["DenoMamba Hourglass (K = 4, Clean Spec)"]
        IN["LDCT Input\n256x256x1"] --> STEM["Stem Conv3x3\n1 -> 48"]
        STEM --> E1["Enc 1: 4x FuseSSM\n256x256x48"]
        E1 -->|"PixelUnshuffle 2x"| E2["Enc 2: 6x FuseSSM\n128x128x96"]
        E2 -->|"PixelUnshuffle 2x"| E3["Enc 3: 6x FuseSSM\n64x64x192"]
        E3 -->|"PixelUnshuffle 2x"| E4["Enc 4 (Bottleneck): 8x FuseSSM\n32x32x384"]

        E4 -->|"PixelShuffle 2x + Skip E3"| D1["Dec 1: 6x FuseSSM\n64x64x192"]
        D1 -->|"PixelShuffle 2x + Skip E2"| D2["Dec 2: 6x FuseSSM\n128x128x96"]
        D2 -->|"PixelShuffle 2x + Skip E1"| D3["Dec 3: 4x FuseSSM\n256x256x48"]
        D3 -->|"+ Skip Stem"| D4["Dec 4 (Refine): 2x FuseSSM\n256x256x48"]
        D4 --> HEAD["Head Conv3x3\n48 -> 1 (+ Input Skip)"] --> OUT["Denoised Output\n256x256x1"]
    end

    subgraph FUSE["Inside a Single FuseSSM Block"]
        ZIN["z_in (H' x W' x C')"] --> SPA["Spatial SSM\nLayerNorm -> 1-Way Mamba\n(L=H'W', D=C', N=16, d_conv=4)"]
        ZIN --> CHA["Channel SSM\nLayerNorm -> 8x8 Patch -> Mamba\n(L=C', D=64) -> Unpatch -> GDFN + Res"]
        ZIN --> ID["Identity Path\nI(z_in)"]

        SPA --> CAT["Concat (3C')"]
        CHA --> CAT
        ID --> CAT

        CAT --> C1["Conv 1x1 (3C' -> C')"]
        CAT --> C3["Conv 3x3 -> Conv 3x3 (3C' -> C')"]
        C1 --> ADD["Element-wise Add (CFM)"]
        C3 --> ADD
        ADD --> ZOUT["z_out (H' x W' x C')"]
    end
```
