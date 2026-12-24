# VCAD-GS

**Distance-aware optimization and image refinement for novel view synthesis with 3D Gaussian splatting**

VCAD-GS (view-conditioned appearance decoding for Gaussian splatting) supports two color paths for rendering novel views. **Use `--preset decoder` for distance-conditioned RGB prediction.** Omitting the preset selects `reference`, which renders spherical harmonic (SH) colors.

The code and experimental workflow have been verified by the author. Trained weights and raw run logs are not bundled in this repository.

## From a Gaussian to a pixel

1. [The appearance model](enhanced_gaussian_model.py) concatenates a learned 32-dimensional vector, a unit viewing direction and the camera-to-Gaussian distance divided by 10. A shared [MLP](networks.py) with two 64-unit hidden layers predicts RGB.
2. [The trainer](train.py) scales selected gradients for nearby Gaussians and penalizes the mean gap between sorted near-field distances. [The renderer](gaussian_renderer/__init__.py) uses predicted RGB when `--decode_rgb` is active.
3. [The refinement network](networks.py) adds a bounded residual to the rasterized image. The correction is limited to 0.1 per color channel.

## Which experiment should I run?

| Question | Presets to compare |
|---|---|
| How does the complete decoder pipeline compare with the local SH baseline? | `baseline` and `decoder` |
| What changes when the rasterizer receives MLP colors instead of SH colors with the same appearance option enabled? | `reference` and `decoder` |
| How do individual switches affect the SH configuration? | `reference` and one of the `no_*` presets |

The [earlier snapshot](https://github.com/Tianhonghao/VCAD-GS/tree/f2db9766a78436581c3953d899237a149b1fa451) used SH colors. The current protocol saves inference state and scores held-out views offline. In particular, the current appearance initialization uses a standard deviation of `0.1`, and the optimizer starts the embeddings at `feature_lr`. Record these settings when comparing runs.

## Installation

Use a CUDA-capable NVIDIA GPU, a C++ compiler, Conda and a matching CUDA toolkit with `nvcc`. The original `environment.yml` targets PyTorch 1.12.1 and CUDA 11.6. Run from the repository root. Both local extensions compile during installation. AlexNet weights download on first use.

```bash
git clone https://github.com/Tianhonghao/VCAD-GS.git
cd VCAD-GS
git rev-parse HEAD
conda env create -f environment.yml
conda activate gaussian_splatting
python -c "import torch, simple_knn._C, diff_gaussian_rasterization; assert torch.cuda.is_available()"
python -m unittest -v test_protocol
```

### Tested runtime

The [RTX 4090 validation run](https://github.com/Tianhonghao/VCAD-GS/tree/21a776b9ba4e5d0dad1e33d44c989b567b3e2fe6) used Windows, Python 3.10.16, PyTorch 2.7.0+cu126, torchvision 0.22.0+cu126, NumPy 1.26.4 and LPIPS 0.1.4. Both CUDA extensions were already installed. If you change PyTorch or CUDA versions, rebuild the extensions for that environment.

All five protocol tests passed. On a local COLMAP reconstruction of `truck` (22 training views, 4 test views), `baseline`, `reference` and `decoder` each completed 1,200 training iterations, snapshot reload, rendering and offline evaluation. This short run checks the pipeline. The [reported results](#reported-results) below come from the authors’ benchmark experiments.

## Prepare COLMAP data

Download the datasets from the providers below under their respective terms. Extract each scene under its dataset directory with `sparse/0/` containing cameras, images and points3D in COLMAP format. Keep image filenames consistent with the camera records. Use the prepared COLMAP inputs for Deep Blending and Tanks and Temples.

| Root argument | Scene directories | RGB folder |
|---|---|---|
| `--mipnerf360` | `bicycle`, `flowers`, `garden`, `stump`, `treehill` | `images_4` |
| `--mipnerf360` | `room`, `counter`, `kitchen`, `bonsai` | `images_2` |
| `--deepblending` | `drjohnson`, `playroom` | `images` |
| `--tanksandtemples` | `truck`, `train` | `images` |

The loader caps input width at 1,600 pixels with proportional height. Each scene is sorted by image name. Indices 0, 8, 16 and so on form the test set. All remaining views are training inputs. This table lists the supported scenes for evaluation.

## Run one scene

Start with a command preview, then a short GPU smoke test. Replace `data/db` with the directory containing `playroom`. The smoke test checks the pipeline and is too short for benchmark comparisons.

```bash
python full_eval.py -db data/db --scenes playroom --preset decoder --dry-run
python full_eval.py -db data/db --scenes playroom --preset decoder --iterations 20 --output_path smoke
```

For a 40,000-step comparison, use the same data roots for all presets. A subset of roots is also supported. Use a fresh output path for repeat runs.

```bash
python full_eval.py -db data/db -tat data/tandt -m360 data/360 --preset baseline
python full_eval.py -db data/db -tat data/tandt -m360 data/360 --preset decoder
python full_eval.py -db data/db -tat data/tandt -m360 data/360 --preset reference
```

| Preset | Configuration |
|---|---|
| `baseline` | Local trainer with standard SH schedule and optional modules disabled |
| `reference` | Near-field scaling and range penalty, appearance option, SH rendering and residual U-Net |
| `no_appearance` | Reference with regular SH schedule and SH gradient scaling |
| `no_refinement` | Reference without U-Net and its auxiliary loss |
| `no_penalty` | Reference with distance loss weight zero |
| `no_boost` | Reference with gradient multiplier one |
| `decoder` | Same flags as `reference` plus `--decode_rgb` for predicted RGB |

The appearance option alone freezes SH degree progression and selects embedding gradients for scaling. Only the `decoder` preset feeds MLP colors to the rasterizer. Keep its results separate from SH comparisons. Defaults include threshold `5`, multiplier `2`, penalty weight `0.05` and seed `0`. GPU kernels may vary across runs.

### Check a three-way comparison

Point `-tat` to the directory containing `truck/`. Run all three commands with the same scene and a fresh output root. The number of registered views depends on the COLMAP reconstruction.

```bash
python full_eval.py -tat data/tandt --scenes truck --preset baseline --iterations 1200 --output_path eval/truck-check
python full_eval.py -tat data/tandt --scenes truck --preset reference --iterations 1200 --output_path eval/truck-check
python full_eval.py -tat data/tandt --scenes truck --preset decoder --iterations 1200 --output_path eval/truck-check
python check_results.py --root eval/truck-check
```

[check_results.py](check_results.py) compares the preset flags, seed, view splits, image dimensions recorded in `run.json`, and SHA-256 hashes of the reference PNGs. It checks that each view has a render and finite scores, then recomputes the scene means from `per_view.json`. To recalculate the individual scores from images, use [the offline evaluator](#inspect-and-repeat-evaluation).

## Reported results

The tables below summarize the verified benchmark and configuration comparisons reported in the manuscript (*Distance-aware optimization and image refinement for novel view synthesis with 3D Gaussian splatting*, Tian et al.). Experiments used PyTorch with CUDA on an NVIDIA GeForce RTX 4090 for `40,000` iterations. In these tables, `VCAD-GS` corresponds to the `reference` configuration (spherical harmonic rendering path).

The manuscript notes [commit `f2db976`](https://github.com/Tianhonghao/VCAD-GS/tree/f2db9766a78436581c3953d899237a149b1fa451) (where training used AlexNet LPIPS and standalone evaluation used VGG). The current `main` branch additionally persists `inference.pt` and uses AlexNet LPIPS in both `train.py` and `metrics.py`.

### Deep Blending (Table 1)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| 3DGS | 33.31 | 0.969 | 0.037 |
| Mip-Splatting | 33.33 | 0.969 | 0.039 |
| gsplat | 31.47 | 0.966 | 0.054 |
| Scaffold-GS | 33.08 | 0.966 | 0.048 |
| 3DGS-MCMC | 33.64 | 0.971 | 0.036 |
| PGSR | 33.27 | 0.968 | 0.039 |
| **VCAD-GS** | **36.04** | **0.989** | **0.027** |

### Mip-NeRF 360 (Table 2)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| 3DGS | 27.43 | 0.814 | 0.257 |
| Mip-Splatting | 27.49 | 0.815 | 0.258 |
| Taming 3DGS | 27.22 | 0.793 | 0.305 |
| PGSR | 27.20 | 0.819 | 0.233 |
| Scaffold-GS | 27.71 | 0.813 | 0.262 |
| 3DGS-MCMC | 27.98 | 0.835 | 0.224 |
| **VCAD-GS** | **31.36** | **0.928** | **0.174** |

### Tanks and Temples (Table 3)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| 3DGS | 23.89 | 0.831 | 0.165 |
| Nerfstudio | 22.04 | 0.743 | 0.270 |
| Gaussian Opacity Fields | 22.39 | 0.825 | 0.172 |
| Zip-NeRF | 24.63 | 0.840 | **0.131** |
| PGSR | 23.21 | 0.832 | 0.146 |
| Mip-Splatting | 23.93 | 0.833 | 0.166 |
| **VCAD-GS** | **29.15** | **0.895** | 0.141 |

### Training configuration comparisons on four Mip-NeRF 360 scenes (Table 4)

| Configuration | Preset | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| 3DGS (baseline) | `baseline` | 27.21 | 0.803 | 0.275 |
| Appearance flag off | `no_appearance` | 27.34 | 0.863 | 0.211 |
| No refinement | `no_refinement` | 28.45 | 0.882 | 0.193 |
| No distance penalty | `no_penalty` | 27.36 | 0.862 | 0.204 |
| **VCAD-GS** | `reference` | **31.36** | **0.928** | **0.174** |

Scores are descriptive comparisons across methods whose LPIPS backbone, input normalization and scene weighting may differ. Table 4 averages four Mip-NeRF 360 scenes.

## Inspect and repeat evaluation

For the decoder smoke test, check `smoke/decoder/summary_20.json` and the scene folder below. Verify that the saved training command includes `--decode_rgb`, that the test view list is nonempty and that PSNR, SSIM and LPIPS are finite. Before comparing two presets, confirm their `views.json` files and ground-truth images agree.

For example, after the smoke test run these commands from the same environment.

```bash
python render.py -m smoke/decoder/deepblending/playroom --iteration 20 --skip_train
python metrics.py -m smoke/decoder/deepblending/playroom/test/ours_20
```

Each scene directory contains `run.json` with the training command, settings, hardware, split names and image dimensions. Keep `cfg_args` and both `point_cloud/iteration_N` files together. The PLY stores primitives and `inference.pt` stores the active SH degree and optional network state, including batch normalization buffers. Use trusted snapshots only. Legacy PLY files alone support SH rendering only. Neural inference snapshots do not support resuming optimization.

Under `test/ours_N`, `views.json` maps PNG names to source views. Check `renders/` against `gt/`. The evaluator writes `per_view.json` and `results.json`. It averages view scores within each scene. The batch runner writes `summary_N.json` with equal weight per scene in each dataset for the current invocation. Archive this file before evaluating a different subset in the same directory.

Offline evaluation uses 8-bit RGB PNGs, PSNR in dB from global RGB mean squared error (floor `1e-12`), SSIM with an 11-pixel window, and AlexNet LPIPS with `[0,1]` inputs normalized to `[-1,1]`. Online validation uses floating-point images before PNG quantization. Compare methods using offline scores. The optional `--save_distances` flag on `render.py` exports per-Gaussian radial distances, not pixel depths.

For a reproducibility report, archive the commit ID, environment export, data version, `run.json`, per-view scores and summary for each preset. Check view lists and dimensions before comparing runs. Review local paths before sharing metadata.

## Dataset downloads

- [Deep Blending](https://repo-sam.inria.fr/fungraph/deep-blending/)
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)
- [Tanks and Temples](https://tanksandtemples.org/download/)
- [COLMAP inputs for Tanks and Temples and Deep Blending](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)

## Credits and terms

Derived from [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) by Bernhard Kerbl, Georgios Kopanas, Thomas Leimkuehler and George Drettakis. See [LICENSE.md](LICENSE.md) for the original non-commercial research and evaluation terms. The [original README](README.upstream.md) describes the upstream project, including viewers and assets omitted from this source snapshot.

The local CUDA extensions derive from [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization) and [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn). Refer to their license files and the [GLM notice](submodules/diff-gaussian-rasterization/third_party/glm/copying.txt) for third-party terms.
