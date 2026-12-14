# CLAUDE.md

Fork of [DreamTechAI/Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) adding native Apple MLX inference (Apple Silicon) for the Direct3D-V3 cascade: reference image + aligned coarse mesh → sparse SDF diffusion at 512³ / 1024³ / 1536³ → mesh.

## Iso-upstream rule (hard constraint)

This fork must stay trivially mergeable with upstream:

- **Never modify upstream PyTorch files.** All MLX code lives in additive `*_mlx.py` files next to the upstream file they mirror, with the same classes, methods and call order, so a side-by-side diff shows only PyTorch↔MLX op substitutions. `tests/test_mirror_mlx.py` checks the mirror mechanically (`ast`).
- Every difference from the reference is an op substitution or a deviation marked with a comment starting with `MLX:` that gives its reason (no such MLX op, a CUDA-only dependency, a measured framework constraint). `docs/mlx.md` lists them all. An unmarked difference is a bug, including the ones that look like improvements.
- Reference quirks are ported as they execute (e.g. `prepare_image` feeds the encoder BGR). Fixing one is a deviation the user decides.
- **Iso-upstream includes the runtime dtype policy.** The reference runs under `torch.autocast("cuda", bfloat16)` with bfloat16 weights: Linear inputs are cast to bfloat16, every LayerNorm/RMSNorm runs in float32, and the DINOv3 features leave the encoder in float32. MLX has no autocast and promotes instead (a float32 array, 0-d included, upcasts a bfloat16 expression), so the casts are explicit. `tests/test_smoke_mlx.py` asserts the denoiser output stays in the weight dtype.
- The only upstream files touched: `README.md` (MLX section), `.gitignore` (appended entries), and `direct3d/__init__.py` and `direct3d/schedulers/__init__.py` (both tolerate a torch-free install).

## Layout

- `direct3d/pipeline_mlx.py`, `direct3d/models/*_mlx.py`, `direct3d/schedulers/*_mlx.py`, `direct3d/utils/*_mlx.py`, `infer_mlx.py`: the port.
- The two CUDA extensions of `third_party/` are ported inside the file that calls them: `voxelization_mlx.py` (a Metal kernel, `mx.fast.metal_kernel`) and `fill_holes_mlx.py` (numpy).
- `flash_attn` → `mx.fast.scaled_dot_product_attention`, one window at a time, by blocks of query rows (`sparse_atten_mlx.py`).
- DINOv3 ViT-H+/16 and BiRefNet are **reused from mlx-vlm** (`mlx_vlm.models.idol`), reading the original Hugging Face checkpoints; do not re-port them.
- VecShape (coarse mesh generator) is ported in its own fork, `dgrauet/VecShape-mlx`; `inputs_mlx.py` imports `vecshape.pipeline_mlx` when `--coarse-mesh` is absent (optional install, `pip install --no-deps`).
- Not ported: the Qwen-Image normal-map step. Without `--coarse-mesh`, `infer_mlx.py` needs `--no-enhance`.

## Weights

- Converted by mlx-forge (recipe `direct3d_v3`): `dgrauet/direct3d-v3-1.1-mlx` (bfloat16) — override with `DIRECT3D_MLX_WEIGHTS_DIR`. Tensor names are the upstream `state_dict` names behind a component prefix; `checkpoint_mlx.load_denoiser` also reads the upstream FP32 `model.safetensors` directly (only Linear weights, same layout).
- `facebook/dinov3-vith16plus-pretrain-lvd1689m` is gated: accept its licence and log in to Hugging Face.

## Tests

```bash
# Unit + parity suites (~35 s). Parity tests skip themselves without PyTorch.
.venv/bin/python -m pytest -q tests
```

- `.venv` is a uv-managed Python 3.12 env (`uv pip install --python .venv/bin/python -r requirements_mlx.txt -r requirements_parity.txt`); it has no pip.
- `tests/parity/_reference.py` runs the **unmodified reference** on the CPU in float32 with a `flash_attn` stand-in; `tests/parity/cuda_stand_ins.py` compiles the upstream `.cu` sources for the CPU (prelude + rewritten kernel launch, built into `tests/parity/.build`). Expected values are never derived by hand.
- `tests/parity/compare_pipeline_pytorch.py` is the pipeline gate: reference pipeline vs MLX pipeline on the same image, mesh and injected noise, recording every denoiser forward and every stage mesh. Needs the weights; run manually. Results live in `docs/mlx.md`.
- transformers must stay `<4.58` for the parity env: the reference reads `backbone.rope_embeddings`, renamed in transformers 5.

## Workflow

- Commit messages follow Conventional Commits. All repo content is written in English.
- `upstream` remote is fetch-only (push URL disabled).
