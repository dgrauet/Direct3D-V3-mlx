# Direct3D-V3: Latent-Free Diffusion Transformers in the Native Voxel Domain

<div align="center">

**ACM Transactions on Graphics (SIGGRAPH Asia 2026)**

Shuang Wu<sup>1,2</sup>, Jiachen Qian<sup>2,3</sup>, Youtian Lin<sup>1</sup>, Feihu Zhang<sup>2</sup>, Philip Torr<sup>4</sup>, Yao Yao<sup>1</sup>, and Xun Cao<sup>1</sup>

<sup>1</sup>Nanjing University &nbsp; <sup>2</sup>DreamTech &nbsp; <sup>3</sup>The University of Hong Kong &nbsp; <sup>4</sup>University of Oxford

<a href="https://dreamtechai.github.io/Direct3D-V3"><img src="https://img.shields.io/badge/Project%20Page-333399.svg?logo=googlehome" alt="Project Page" height="22"></a>
<a href="https://huggingface.co/spaces/wushuang98/Direct3D-V3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-276cb4.svg" alt="Demo" height="22"></a>
<a href="https://huggingface.co/wushuang98/Direct3D-V3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-d96902.svg" alt="Models" height="22"></a>
<a href="https://huggingface.co/wushuang98/Direct3D-V3-1.1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%201.1-d96902.svg" alt="Model 1.1" height="22"></a>
<a href="https://dl.acm.org/doi/10.1145/3842524"><img src="https://img.shields.io/badge/Paper-00629B.svg" alt="Paper" height="22"></a>
<a href="https://arxiv.org/abs/2611.26511"><img src="https://img.shields.io/badge/arXiv-b5212f.svg?logo=arxiv" alt="arXiv" height="22"></a>

</div>

![Direct3D-V3 teaser: diverse, high-fidelity 3D meshes generated directly in the native voxel domain.](assets/teaser.png)

Direct3D-V3 generates diverse, high-fidelity 3D meshes by modeling raw SDF voxel grids directly with latent-free diffusion transformers, removing the VAE bottleneck used by latent diffusion pipelines.

> **The released model generates meshes with substantially finer surface detail than the version evaluated in the paper.** For image conditioning, we now combine features from four DINOv3 layers. Switching to the Muon optimizer both accelerated training convergence and improved the quality of the generated meshes.

## MLX (Apple Silicon)

This fork adds a native [MLX](https://github.com/ml-explore/mlx) port of the Direct3D-V3 cascade for Apple Silicon. The PyTorch code is untouched; every `*_mlx.py` file mirrors the upstream file next to it. See [docs/mlx.md](docs/mlx.md) for the list of ported units, every deviation from the reference and the parity measurements.

**What runs:** background removal (BiRefNet), DINOv3 conditioning, voxelization of the coarse mesh (Metal kernel), the 512 / 1024 / 1536 sparse diffusion stages, sparse marching cubes and hole filling. No PyTorch, CUDA or FlashAttention is needed.

**Coarse mesh:** without `--coarse-mesh`, `infer_mlx.py` generates it with the MLX port of VecShape ([dgrauet/VecShape-mlx](https://github.com/dgrauet/VecShape-mlx)), an optional install (below).

**Normal map:** as in `infer.py`, when VecShape generates the coarse mesh, Qwen-Image-2.1-Turbo turns the image into a surface normal map for Direct3D-V3. This step runs on the MLX port of the Qwen-Image pipeline in [mflux](https://github.com/filipstrand/mflux), an optional install (below), with an 8-bit pack of the model under the Qwen Research License. Pass `--no-enhance` to skip it. On one image, from the same noise, it gives the diffusers image within 2.5/255 on average (PSNR 36 dB).

**Gradio demo:** `app_mlx.py` is the port of `app.py` (`pip install gradio==6.32.0`, plus the two optional installs below).

```bash
git clone https://github.com/dgrauet/Direct3D-V3-mlx.git
cd Direct3D-V3-mlx
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements_mlx.txt

python infer_mlx.py --image assets/input_imgs/6_normal.png --coarse-mesh assets/coarse_meshes/6.obj

# Optional: generate the coarse mesh from the image with VecShape
pip install --no-deps git+https://github.com/dgrauet/VecShape-mlx.git
pip install opencv-python-headless
python infer_mlx.py --image assets/input_imgs/0.png --no-enhance

# Optional: add the Qwen-Image normal-map step (17 GB download)
pip install mflux==0.24.0
python infer_mlx.py --image assets/input_imgs/0.png --low-ram

# Optional: the Gradio demo
pip install gradio==6.32.0
python app_mlx.py --low-ram
```

```python
from direct3d.pipeline_mlx import Direct3DV3Pipeline

pipeline = Direct3DV3Pipeline.from_pretrained()
pipeline("assets/input_imgs/6_normal.png", "assets/coarse_meshes/6.obj", resolution=1024, seed=2026).export("generated.glb")
```

- **Weights.** `dgrauet/direct3d-v3-1.1-mlx` (bfloat16, converted with [mlx-forge](https://github.com/dgrauet/mlx-forge)) is the default; set `DIRECT3D_MLX_WEIGHTS_DIR` or pass `--model` to use a local directory. The upstream repository layout with FP32 checkpoints loads as well.
- **DINOv3 is gated.** Accept the licence of `facebook/dinov3-vith16plus-pretrain-lvd1689m` and log in (`hf auth login`). The DINOv3 and BiRefNet models are the MLX ports of [mlx-vlm](https://github.com/Blaizzy/mlx-vlm), reading the original checkpoints.
- **Seeds.** MLX does not draw the noise torch draws: a seed does not reproduce the mesh of the PyTorch pipeline.
- **Low-RAM mode.** `--low-ram` streams the transformer blocks of VecShape, Qwen-Image and Direct3D-V3 from the disk, one in memory at a time, and releases each auxiliary model once it has run. The result is identical and the speed is the same. On one image at 512 the peak process footprint went from 35.5 GB to 19.9 GB; what remains is the VAE decoding of the Qwen-Image step. Without `--low-ram` the Qwen-Image step alone peaks near 37 GB.
- **Options.** `infer_mlx.py` takes the options of `infer.py` (`--resolution`, `--steps`, `--cfg`, `--max-tokens`, `--target-faces`, ...).

On an M2 Pro with 32 GB the 512 stage takes under 5 minutes (15 steps, about 12,000 tokens); the 1024 stage takes about 41 minutes (54,000 tokens), and the 1536 stage costs minutes per denoiser forward and needs most of the memory. Measurements are in [docs/mlx.md](docs/mlx.md).

## Version 1.1

We retrained all three stages (512, 1024, and 1536), increasing the number of transformer blocks from 17 to 22 and reducing the decoder hidden size from 8 to 4. On some character designs, version 1.1 produces finer geometric detail and more clearly defined surface patterns, such as engravings on armor.

## News

- **2026.11.19**: Inference code and models are released.
- **2026.11.19**: The [project page](https://dreamtechai.github.io/Direct3D-V3) and [paper](https://dl.acm.org/doi/10.1145/3842524) are released.
- **2026.08.25**: Direct3D-V3 is accepted to ACM Transactions on Graphics (SIGGRAPH Asia 2026).

## TODO

- ✅ Release the inference code and models.
- ✅ Release [VecShape](https://github.com/DreamTechAI/VecShape), our Stage 1 coarse mesh generator.
- [ ] Release the latent-free texture generation model.
- [ ] Release the training code.

## Input preparation

### Coarse mesh

By default, `infer.py` uses VecShape to generate a coarse mesh from the reference image, then passes that mesh directly to the Direct3D-V3 cascade. At the default resolution of 1024, the cascade runs the 512 and 1024 stages in order. Choose 1536 to add the final stage.

To refine your own mesh, pass an aligned OBJ, GLB, or PLY with `--coarse-mesh`. Direct3D-V3 then uses your reference image directly and skips both VecShape and Qwen.

### Reference image

For richer geometric detail, we recommend preparing a **surface normal map or white clay image** from your RGB input with **ChatGPT (GPT Image 2.5)**. [Lotus-2](https://github.com/EnVision-Research/Lotus-2) is another option for predicting surface normal maps. Preserve the original viewpoint, silhouette, proportions, and as much fine geometry as possible, including small grooves, sharp edges, and thin structures. Detailed geometric cues in the conditioning image help Direct3D-V3 generate meshes with finer surface detail.

Use the original RGB image for VecShape and the aligned normal map or white clay render for Direct3D-V3. [Compare the generated meshes](docs/reference-images.md) or [generate a normal map in Python](#python-inference).

## Installation

The demo uses Python 3.12, PyTorch 2.14.1, and CUDA 13.0 on Linux. Install the CUDA 13.0 toolkit and a C++20 compiler before building the GPU extensions.

```bash
git clone https://github.com/DreamTechAI/Direct3D-V3.git
cd Direct3D-V3
conda create -n direct3d-v3 python=3.12 -y
conda activate direct3d-v3

pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt gradio==6.32.0 setuptools wheel packaging psutil ninja

# Install FlashAttention 2 with C++20 support for PyTorch 2.14
CXXFLAGS="-std=c++20" pip install --no-build-isolation \
    git+https://github.com/Dao-AILab/flash-attention.git@edb5c76ee329b18ed95d1f7ea9aa522a1331ab7d

# Install voxelization and hole filling
pip install --no-build-isolation ./third_party/voxelization ./third_party/fill_holes

# Install VecShape for the demo and for CLI inference without --coarse-mesh
pip install git+https://github.com/DreamTechAI/VecShape.git
```

## Model weights

`infer.py` and `app.py` load weights from `wushuang98/Direct3D-V3-1.1` on Hugging Face by default. The 1.1 checkpoints store FP32 weights and use BF16 for inference by default. Use `--model` to select another Hub repository or a local model directory.

Both entry points load `wushuang98/VecShape` by default for coarse mesh generation. Use `--vecshape-model` to select another Hub repository or a local model directory.

The model directory should have the following layout:

```text
config.json
model_index.json
shape_transformers_512/
    config.json
    model.safetensors
shape_transformers_1024/
    config.json
    model.safetensors
shape_transformers_1536/
    config.json
    model.safetensors
```

`from_pretrained` reads the `model_index` path from the root `config.json`, then loads each denoiser with the architecture and sampling settings in its own directory. Earlier releases use `model_index.json` directly. Calling `.to("cuda")` places all three denoisers on the selected GPU. Pass `revision=` to pin the model repository's weights and configs together.

The `image_encoder` field in `model_index.json` selects the DINOv3 encoder. It accepts a Hugging Face model ID or a directory in the same model repository such as `./image_encoder`.

## Inference

VecShape builds a coarse mesh from the original image. Qwen-Image-2.1-Turbo uses `assets/prompt_normal.txt` to generate a surface normal map from the same image. The normal map and coarse mesh guide Direct3D-V3 1.1 through the 512 and 1024 stages. **The default command uses Qwen under its research license. Commercial use of Qwen requires separate permission from its publisher.** [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE)

```bash
python infer.py --image assets/input_imgs/6.png
```

The command saves `output.glb` by default. Add `--no-enhance` to use the original image for both VecShape and Direct3D-V3. To use an existing coarse mesh and a prepared reference image, pass their paths with `--coarse-mesh` and `--image`.

### Python inference

From the repository root, use the same RGB image for VecShape and Qwen Turbo. The Turbo checkpoint supplies its eight-step sampling schedule. Direct3D-V3 combines the coarse mesh with the normal map generated by Qwen. [Qwen license notes](#license)

```python
from pathlib import Path

import torch
import trimesh
from diffusers import QwenImage21Pipeline
from direct3d import Direct3DV3Pipeline
from PIL import Image
from vecshape import VecShapePipeline

image = Image.open("assets/input_imgs/6.png")
vecshape = VecShapePipeline.from_pretrained("wushuang98/VecShape").to("cuda")
shape = vecshape(image, seed=2026)
coarse = trimesh.Trimesh(shape.vertices, shape.faces, process=False)
del vecshape

editor = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16)
editor.enable_model_cpu_offload()
prompt = Path("assets/prompt_normal.txt").read_text(encoding="utf-8").strip()
normal_map = editor(image=image, prompt=prompt, width=1280, height=1280, generator=torch.Generator("cuda").manual_seed(2026)).images[0]
del editor

pipeline = Direct3DV3Pipeline.from_pretrained("wushuang98/Direct3D-V3-1.1").to("cuda")
pipeline(normal_map, coarse, resolution=1024, seed=2026).export("generated.glb")
```

### Inference options

- **Batch input.** Pass `--image ./rgb_images --output ./generated`. Each mesh is generated and saved before processing the next image. For custom meshes, add `--coarse-mesh ./coarse_meshes` with matching filenames such as `chair.png` and `chair.obj`.
- **Sampling.** Each Direct3D-V3 stage defaults to 15 steps and CFG 4.0. Use `--steps-1024` and `--cfg-1024` to override just that resolution, or `--steps` and `--cfg` for all active resolutions. In Python, pass a resolution-keyed dictionary such as `num_inference_steps={1024: 20}` or `guidance_scale={1024: 5.0}`.
- **GPU memory.** If you run out of memory, lower `--max-tokens` (`max_tokens` in Python) from its default of 180,000. Fewer tokens can reduce fine surface detail.
- **Triangle count.** The default target is 4 million faces. Set `--target-faces` to change it or `--no-simplify` to keep all faces (`target_faces=None` in Python).
- **Single checkpoint.** Use `--checkpoint ./model.safetensors --resolution 512` to run just the 512 stage after VecShape. To start from an existing mesh, also supply `--coarse-mesh`. Use `--model` to override the checkpoint's config repository.

## Gradio demo

Launch the demo, then open the URL printed by Gradio.

```bash
python app.py
```

Upload an RGB image or select an example, choose a resolution, and click **Generate**. VecShape generates the coarse mesh from the original image. **Enhance image with Qwen Turbo** uses `assets/prompt_normal.txt` by default to generate the surface normal map for Direct3D-V3 1.1. Turn it off to use the original image for both models. The foreground preview shows the reference used by Direct3D-V3 after background removal. [Qwen license terms](#license)

Inspect the generated mesh in **White clay** or **Normal** view and download the GLB. Under **Sampling and mesh options**, you can adjust per-stage steps and CFG or set a triangle target from 100,000 to 5 million (default 4 million).

## Citation

```bibtex
@article{wu2026direct3dv3,
  title   = {{Direct3D-V3}: Latent-Free Diffusion Transformers in the Native Voxel Domain},
  author  = {Wu, Shuang and Qian, Jiachen and Lin, Youtian and Zhang, Feihu and
             Torr, Philip and Yao, Yao and Cao, Xun},
  journal = {ACM Transactions on Graphics},
  year    = {2026},
  volume  = {45},
  number  = {6},
  articleno = {244},
  doi     = {10.1145/3842524}
}
```

## License

The Direct3D-V3 source is released under the MIT License. External weights and dependencies retain their respective licenses. [MIT License](LICENSE)

The CLI and Gradio demo use Qwen-Image-2.1-Turbo by default to prepare a reference image during inference. Its weights are downloaded from Qwen's repository. The Qwen Research License permits non-commercial research or evaluation. Commercial use of Qwen requires a separate license from its publisher. If you use Qwen or its outputs to create, train, fine-tune, or improve a model that you make available to others, section 4(b) also requires attribution in that model's documentation. [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE)
