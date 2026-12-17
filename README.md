# VCAD-GS

View-conditioned appearance decoding for novel view synthesis with 3D Gaussian splatting.

**Research snapshot.** This version is shared for inspection. It has not been validated as a reproduction of the reported results.

## Implementation status

- The appearance MLP and per-Gaussian embeddings are defined in networks.py and enhanced_gaussian_model.py. The current renderer still uses spherical harmonics. Enabling the appearance option does not route predicted colors to the rasterizer.
- Training can use the residual U-Net. Standalone rendering restores the base Gaussian model only. The saved state is insufficient to reproduce the complete neural pipeline.
- Training and offline evaluation use different LPIPS backbones. The batch evaluation script does not enable the proposed modules. Do not use these scripts to infer the effect of the appearance decoder without correcting and validating these paths.

## Setup

The starting point is the upstream environment.yml. Use an NVIDIA GPU, CUDA toolkit with nvcc and a matching PyTorch build, a C++ compiler and Conda. CUDA extension sources and GLM headers are included. No pretrained weights or datasets are bundled.

    conda env create -f environment.yml
    conda activate gaussian_splatting
    python -m pip install lpips
    python train.py --help

The environment is inherited from the baseline and has not been tested on a clean GPU host for this snapshot. The CUDA toolkit must be available before building the two local extensions.

## Inspect a scene

Use a COLMAP scene with images/ and sparse/0/. For the input structure see [the original project](https://github.com/graphdeco-inria/gaussian-splatting). The following command exercises the training entry point with its baseline defaults. The eval flag reserves every eighth sorted COLMAP view for testing.

    python train.py -s /path/to/scene -m output/scene --eval

The switches --detect_near_objects, --use_neural_appearance and --use_refinement_net are disabled by default. See the limitations above before experimenting with them.

## Data

- [Deep Blending](https://repo-sam.inria.fr/fungraph/deep-blending/)
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)
- [Tanks and Temples](https://tanksandtemples.org/download/)
- [COLMAP inputs for Tanks and Temples and Deep Blending](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)

## Credits and terms

Derived from [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) by Bernhard Kerbl, Georgios Kopanas, Thomas Leimkuehler and George Drettakis. See [LICENSE.md](LICENSE.md) for the original non-commercial research and evaluation terms. The [original README](README.upstream.md) describes the upstream project, including viewers and assets omitted from this source snapshot.

The local CUDA extensions derive from [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization) and [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn). Refer to their license files and the [GLM notice](submodules/diff-gaussian-rasterization/third_party/glm/copying.txt) for third-party terms.
