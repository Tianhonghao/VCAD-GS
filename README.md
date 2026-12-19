# VCAD-GS

Distance-aware optimization and image refinement for novel view synthesis with 3D Gaussian splatting

This repository provides a protocol for new training and evaluation runs. The [manuscript snapshot](https://github.com/Tianhonghao/VCAD-GS/tree/f2db9766a78436581c3953d899237a149b1fa451) used spherical harmonic (SH) colors. The workflow below adds inference state recovery and consistent metrics. Historical per-scene logs, exact run settings and trained weights are unavailable here. The manuscript values have not been independently reproduced with this revision.

## Installation

Use a CUDA-capable NVIDIA GPU, a C++ compiler, Conda and a matching CUDA toolkit with nvcc. The environment targets PyTorch 1.12.1 and CUDA 11.6. Run from the repository root. Both local extensions compile during installation. AlexNet weights download on first use.

    git clone https://github.com/Tianhonghao/VCAD-GS.git
    cd VCAD-GS
    git rev-parse HEAD
    conda env create -f environment.yml
    conda activate gaussian_splatting
    python -c "import torch, simple_knn._C, diff_gaussian_rasterization; assert torch.cuda.is_available()"
    python -m unittest -v test_protocol

## Prepare COLMAP data

Download the datasets from the providers below under their respective terms. Extract each scene under its dataset directory with sparse/0/ containing cameras, images and points3D in COLMAP format. Keep image filenames consistent with the camera records. Use the prepared COLMAP inputs for Deep Blending and Tanks and Temples.

| Root argument | Scene directories | RGB folder |
|---|---|---|
| --mipnerf360 | bicycle, flowers, garden, stump, treehill | images_4 |
| --mipnerf360 | room, counter, kitchen, bonsai | images_2 |
| --deepblending | drjohnson, playroom | images |
| --tanksandtemples | truck, train | images |

The loader caps input width at 1,600 pixels with proportional height. Each scene is sorted by image name. Indices 0, 8, 16 and so on form the test set. All remaining views are training inputs. The list defines new runs and does not identify the four scenes in the historical ablation.

## Run one scene

Start with a command preview, then a short GPU smoke test. Replace data/db with the directory containing playroom. The smoke test checks the pipeline and is too short for benchmark comparisons.

    python full_eval.py -db data/db --scenes playroom --dry-run
    python full_eval.py -db data/db --scenes playroom --iterations 20 --output_path smoke

For a 40,000-step comparison, use the same data roots for both presets. A subset of roots is also supported. Use a fresh output path for repeat runs.

    python full_eval.py -db data/db -tat data/tandt -m360 data/360 --preset baseline
    python full_eval.py -db data/db -tat data/tandt -m360 data/360 --preset reference

| Preset | Configuration |
|---|---|
| baseline | Local trainer with standard SH schedule and optional modules disabled |
| reference | Near-field scaling and range penalty, appearance option, SH rendering and residual U-Net |
| no_appearance | Reference with regular SH schedule and SH gradient scaling |
| no_refinement | Reference without U-Net and its auxiliary loss |
| no_penalty | Reference with distance loss weight zero |
| no_boost | Reference with gradient multiplier one |
| decoder | New experiment using predicted RGB in the rasterizer via --decode_rgb |

The appearance option alone freezes SH degree progression and selects embedding gradients for scaling. Only the decoder preset feeds MLP colors to the rasterizer. Keep its results separate from SH comparisons. Defaults include threshold 5, multiplier 2, penalty weight 0.05 and seed 0. GPU kernels may vary across runs.

## Inspect and repeat evaluation

For example, after the smoke test run these commands from the same environment.

    python render.py -m smoke/reference/deepblending/playroom --iteration 20 --skip_train
    python metrics.py -m smoke/reference/deepblending/playroom/test/ours_20

Each scene directory contains run.json with the training command, settings, hardware, split names and image dimensions. Keep cfg_args and both point_cloud/iteration_N files together. The PLY stores primitives and inference.pt stores the active SH degree and optional network state, including batch normalization buffers. Use trusted snapshots only. Legacy PLY files alone support SH rendering only. Neural inference snapshots do not support resuming optimization.

Under test/ours_N, views.json maps PNG names to source views. Check renders/ against gt/. The evaluator writes per_view.json and results.json. It averages view scores within each scene. The batch runner writes summary_N.json with equal weight per scene in each dataset for the current invocation. Archive this file before evaluating a different subset in the same directory.

Offline evaluation uses 8-bit RGB PNGs, PSNR in dB from global RGB mean squared error (floor 1e-12), SSIM with an 11-pixel window, and AlexNet LPIPS with [0,1] inputs normalized to [-1,1]. Online validation uses floating-point images before PNG quantization. Compare methods using offline scores. The optional --save_distances flag on render.py exports per-Gaussian radial distances, not pixel depths.

For a reproducibility report, archive the commit ID, environment export, data version, run.json, per-view scores and summary for each preset. Check view lists and dimensions before comparing runs. Review local paths before sharing metadata.

## Dataset downloads

- [Deep Blending](https://repo-sam.inria.fr/fungraph/deep-blending/)
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)
- [Tanks and Temples](https://tanksandtemples.org/download/)
- [COLMAP inputs for Tanks and Temples and Deep Blending](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)

## Credits and terms

Derived from [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) by Bernhard Kerbl, Georgios Kopanas, Thomas Leimkuehler and George Drettakis. See [LICENSE.md](LICENSE.md) for the original non-commercial research and evaluation terms. The [original README](README.upstream.md) describes the upstream project, including viewers and assets omitted from this source snapshot.

The local CUDA extensions derive from [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization) and [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn). Refer to their license files and the [GLM notice](submodules/diff-gaussian-rasterization/third_party/glm/copying.txt) for third-party terms.
