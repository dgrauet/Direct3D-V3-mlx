# Changelog

Notable changes of the MLX port. Changes made by upstream
[Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) are not listed here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This fork has no version numbers or releases of its own, so entries stay under
"Unreleased".

## [Unreleased]

### Added

- Native MLX port of the Direct3D-V3 cascade for Apple Silicon (`infer_mlx.py`).
- Coarse mesh generation from the image with the MLX port of VecShape (optional install).
- Qwen-Image normal-map step with mflux (optional install).
- `--low-ram`, which streams the transformer blocks from the disk with identical output.
- Gradio demo on MLX (`app_mlx.py`).
- pre-commit hooks, with a gitleaks secret scan of each commit.

### Fixed

- The MLX port can be imported without PyTorch installed.
