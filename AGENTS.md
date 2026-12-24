# AGENTS.md

Fork of [DreamTechAI/Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) adding native Apple MLX inference (Apple Silicon) for the Direct3D-V3 cascade: reference image + aligned coarse mesh → sparse SDF diffusion at 512³ / 1024³ / 1536³ → mesh.

## Iso-upstream rule (hard constraint)

This fork must stay trivially mergeable with upstream:

- **Never modify upstream PyTorch files.** All MLX code lives in additive `*_mlx.py` files next to the upstream file they mirror, with the same classes, methods and call order, so a side-by-side diff shows only PyTorch↔MLX op substitutions. `tests/test_mirror_mlx.py` checks the mirror mechanically (`ast`).
- Every difference from the reference is an op substitution or a deviation marked with a comment starting with `MLX:` that gives its reason (no such MLX op, a CUDA-only dependency, a measured framework constraint). `docs/mlx.md` lists them all. An unmarked difference is a bug, including the ones that look like improvements.
- Reference quirks are ported as they execute (e.g. `prepare_image` feeds the encoder BGR). Fixing one is a deviation the user decides.
- **Iso-upstream includes the runtime dtype policy.** The reference runs under `torch.autocast("cuda", bfloat16)` with bfloat16 weights: Linear inputs are cast to bfloat16, every LayerNorm/RMSNorm runs in float32, and the DINOv3 features leave the encoder in float32. MLX has no autocast and promotes instead (a float32 array, 0-d included, upcasts a bfloat16 expression), so the casts are explicit. `tests/test_smoke_mlx.py` asserts the denoiser output stays in the weight dtype.
- The only upstream files touched: `README.md` (MLX section), `.gitignore` (appended entries), and `direct3d/__init__.py` and `direct3d/schedulers/__init__.py` (both tolerate a torch-free install).

## Layout

- `direct3d/pipeline_mlx.py`, `direct3d/models/*_mlx.py`, `direct3d/schedulers/*_mlx.py`, `direct3d/utils/*_mlx.py`, `infer_mlx.py`, `app_mlx.py`: the port.
- The two CUDA extensions of `third_party/` are ported inside the file that calls them: `voxelization_mlx.py` (a Metal kernel, `mx.fast.metal_kernel`) and `fill_holes_mlx.py` (numpy).
- `flash_attn` → `mx.fast.scaled_dot_product_attention`, one window at a time, by blocks of query rows (`sparse_atten_mlx.py`).
- DINOv3 ViT-H+/16 and BiRefNet are **reused from mlx-vlm** (`mlx_vlm.models.idol`), reading the original Hugging Face checkpoints; do not re-port them.
- VecShape (coarse mesh generator) is ported in its own fork, `dgrauet/VecShape-mlx`; `inputs_mlx.py` imports `vecshape.pipeline_mlx` when `--coarse-mesh` is absent (optional install, `pip install --no-deps`).
- The Qwen-Image normal-map step is **reused from mflux** (`QwenImage21Edit`, pinned to 0.24.0, optional install); `direct3d/utils/qwen_mlx.py` wraps it and adds block streaming. It calls mflux's private loader, hence the exact version check. mflux needs transformers 5, which the parity env cannot have (below): test it in a separate env (`requirements_mlx.txt` + `mflux==0.24.0`); `tests/test_qwen_mlx.py` skips itself without mflux.
- `app_mlx.py` (Gradio demo, optional `gradio==6.32.0`) loads and runs the models on one thread (`MLX_THREAD`): a lazy MLX array can only be evaluated by the thread that created it, and Gradio calls from a thread pool. `tests/test_app_mlx.py` skips itself without gradio.
- `--low-ram` streams transformer blocks from the disk in all three models (`checkpoint_mlx.BlockStreamer`, `qwen_mlx.TransformerBlockStreamer`, and `low_ram` in VecShape-mlx). It must never change the output: `tests/test_low_ram_mlx.py` asserts bit-identical forwards.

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
- `tests/parity/compare_qwen_image.py` compares the Qwen-Image step with diffusers, one stage per process: the torch stages need an env with `diffusers>=0.41` (transformers 5), the MLX stage the mflux env. Run manually.
- transformers must stay `<4.58` for the parity env: the reference reads `backbone.rope_embeddings`, renamed in transformers 5.

## Workflow

- Commit messages follow Conventional Commits. All repo content is written in English.
- `upstream` remote is fetch-only (push URL disabled).
- Run `pre-commit install` once per clone, otherwise the secret scan does not run at commit time. gitleaks covers every file; the whitespace hooks only see the port files (`files` pattern in `.pre-commit-config.yaml`), so extend the pattern when a port file has a new kind of path.

## CI and the macOS runner budget

GitHub's macOS runners are scarce (jobs can queue for hours), so the macOS jobs in
`.github/workflows/ci.yml` are a final check, not the development loop: run the full
local gate before pushing and push a pull request once it is ready, not every commit.
They run on pull requests that change code, and with the full matrix on release PRs,
weekly and on demand (`gh workflow run CI`); they are skipped on draft PRs, docs-only
changes and pushes to `main`. Policy: `.github/scripts/ci-plan.sh`.

The repository owner can replace the macOS job of a pull request by a local run: when the
head commit carries a successful `local/macos (default)` status from the owner's account,
the plan job skips it. The status comes from [mac-gate](https://github.com/dgrauet/mac-gate),
run before pushing, and is tied to the commit: each new push needs a new run. Contributors
have nothing to do: without the status, the macOS job runs as usual. The weekly run always
uses GitHub's runners.
