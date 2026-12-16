# MLX port notes

The MLX port mirrors the PyTorch reference file by file: every `*_mlx.py` sits next to the upstream file it ports and keeps its classes, methods and call order. This page lists what is ported, every place where the port differs from the reference, and what was measured against the reference.

## Scope

| Reference unit | MLX counterpart | Checked against |
| --- | --- | --- |
| `direct3d/pipeline.py` `Direct3DV3Pipeline` | `direct3d/pipeline_mlx.py` | pipeline gate (below) |
| `direct3d/schedulers/x0_prediction_sampler.py` `sample_x0` | `x0_prediction_sampler_mlx.py` | reference function, injected noise |
| `direct3d/models/sparse_dit.py` `SparseDiT`, `SparseDiTBlock`, `CamDecoder`, norms, timestep embedding | `sparse_dit_mlx.py` | reference classes, random and released weights |
| `direct3d/models/sparse_atten.py` windowed self-attention, cross-attention, 3D RoPE | `sparse_atten_mlx.py` | reference classes |
| `flash_attn` (CUDA extension) | `mx.fast.scaled_dot_product_attention` in `sparse_atten_mlx.py` | reference classes over a torch stand-in for flash_attn |
| `direct3d/models/decoder.py` `PixelAttentionDecoder` | `decoder_mlx.py` | reference classes |
| `direct3d/models/checkpoint.py` `load_denoiser` | `checkpoint_mlx.py` | strict load of every tensor |
| `direct3d/models/image_encoder.py` `DINOv3FeatureExtractor` | `image_encoder_mlx.py` | reference class |
| `transformers.DINOv3ViTModel` | mlx-vlm `mlx_vlm.models.idol.conditioning.DINOv3` | transformers class, released weights |
| `F.interpolate(bicubic, antialias=True)` | `image_encoder_mlx.interpolate` | torch |
| `direct3d/utils/image.py` `prepare_image` | `image_mlx.py` | reference function, exact |
| `direct3d/utils/image.py` `BackgroundRemover` (BiRefNet, remote code) | `image_mlx.py` over mlx-vlm `mlx_vlm.models.idol.birefnet.BiRefNet` | see below |
| `direct3d/utils/voxelization.py` `voxelize`, `mesh_patches` | `voxelization_mlx.py` | reference functions, exact |
| `third_party/voxelization` (CUDA extension) | Metal kernel in `voxelization_mlx.py` | upstream kernel compiled for the CPU, exact |
| `direct3d/utils/sparse_mc.py` sparse marching cubes | `sparse_mc_mlx.py` (numpy) | reference functions, exact |
| `direct3d/utils/fill_holes.py` + `third_party/fill_holes` (CUDA extension) | `fill_holes_mlx.py` (numpy) | reference function over the upstream extension compiled for the CPU, exact |
| `direct3d/utils/mesh.py` | `mesh_mlx.py` | same library calls |
| `infer.py` | `infer_mlx.py` | — |
| `direct3d/utils/inputs.py` `load_vecshape`, `generate_coarse_mesh` | `inputs_mlx.py`, over the MLX port of VecShape ([dgrauet/VecShape-mlx](https://github.com/dgrauet/VecShape-mlx), optional install) | validated in that repository (`MLX.md`) |
| `infer.py` `load_qwen_editor`, `generate_reference_image` over diffusers `QwenImage21Pipeline` | `infer_mlx.py` and `direct3d/utils/qwen_mlx.py`, over the MLX port of that pipeline in [mflux](https://github.com/filipstrand/mflux) 0.24.0 (optional install) | diffusers pipeline, one image, injected noise, see below |
| `app.py` Gradio demo | `app_mlx.py` | one generation through its API against `infer_mlx.py`, see below |

## Deviations from the reference

Each one is marked in the code with a comment starting with `MLX:`.

**No such op in MLX**

- `flash_attn` → `mx.fast.scaled_dot_product_attention`, one window (or one sequence) at a time, by blocks of query rows so the score matrix stays bounded (`ATTENTION_BLOCK_ELEMENTS`). Rows of an attention are independent; a test shows the blocks equal the single call.
- `torch.polar` / complex rotation in the 3D RoPE → real and imaginary parts carried as two arrays.
- `torch.argsort` on the window ids → numpy stable argsort. The token order inside a window differs from an unstable sort; attention does not depend on it.
- Index bookkeeping without an MLX op (`bincount`, `nonzero`, `searchsorted`, `unique`) runs in numpy: window partition, patch occupancy, sparse marching cubes, hole filling.
- In-place chunk writes in `PixelAttentionBlock` → chunks collected and concatenated.
- `nn.Sequential` parameter names (`seq.1.weight`) are mapped to MLX's `seq.layers.1.weight` at load time.
- `torch.Generator` → `pipeline_mlx.Generator` (MLX key splitting). **A seed does not give the noise torch gives**, so a seed does not reproduce the reference's mesh.

**No autocast in MLX**

The reference runs under `torch.autocast("cuda", bfloat16)` with bfloat16 weights. The port makes the same casts explicitly:

- `SparseDiT`: the latents and the image tokens (float32) are cast to the weight dtype before the first Linear; the timestep embedding is computed in float32 from the float32 timestep, then cast.
- `LayerNorm` / `RMSNorm` of the denoiser and every LayerNorm of DINOv3 run in float32 and cast back; the four DINOv3 feature maps leave the encoder in float32, as `backbone.norm` does under autocast.
- Sampler timesteps are numpy float32 scalars entering MLX expressions as Python floats (a float32 MLX array, 0-d included, would promote the bfloat16 latents). `torch.linspace` is reproduced bit for bit.
- `BackgroundRemover`: the reference runs BiRefNet under `torch.autocast(float16)`, a per-op mix MLX cannot reproduce; the MLX model runs in float32.

**CUDA-only dependency**

- `third_party/voxelization` → a Metal kernel with the same structure (one thread per triangle, 13-axis separating-axis test). Metal has no double: the double literals of the CUDA source become float. They only place the candidate box; the intersection test is float in both.
- `third_party/fill_holes` → numpy, loop by loop, float32 like the kernel (double for the edge-length test, as in the kernel).
- The voxel grid is a `(dim, dim, dim)` array, not a flat one: MLX array dimensions are 32-bit and 1536³ does not fit.

**Framework constraints**

- `mx.eval` after each transformer block, each decoder chunk and each sampling step (lazy graph, Metal command-buffer budget).
- The allocator's buffer cache is capped at 2 GB (`CACHE_LIMIT`): measured at 512, process footprint 15.6 GB → 14.3 GB, same time per step.
- No device moves: `Direct3DV3Pipeline.to()` is a no-op and the encoder is not offloaded between stages.
- `infer_mlx.py` generates every coarse mesh first, then releases VecShape before loading Direct3D-V3. The reference keeps VecShape on the CPU while Direct3D-V3 holds the GPU and alternates per image; with unified memory both would share the same RAM.

**Gradio demo**

- An MLX array that is still lazy (the weights `mx.load` maps, among others) can only be evaluated by the thread that created it (MLX 0.32.5: `There is no Stream(gpu, 0) in current thread`), and Gradio runs each event, and each step of a generator, on any thread of its pool. `app_mlx.py` loads the models and runs every step of `generate` on one dedicated thread (`MLX_THREAD`, `on_mlx_thread`). A cancelled generation finishes its current step before the next one starts.
- The three models stay loaded between generations, as in `app.py`. Without `--low-ram` their weights stay resident once used (about 9 GB for VecShape, 17 GB for Qwen-Image, 2.8 GB per Direct3D-V3 stage); with `--low-ram` they are streamed or loaded again for each generation.
- `main` loads the Qwen-Image editor itself, to pass `--qwen-model` and `--low-ram`, and hands it to `build_demo`.

**Qwen-Image normal-map step**

- diffusers' `QwenImage21Pipeline` is not ported here: `direct3d/utils/qwen_mlx.py` calls mflux's port of it (`QwenImage21Edit`), a whole third-party component pinned to mflux 0.24.0. The call keeps the reference's arguments (prompt file, 1280 × 1280) and mflux's defaults for the Turbo checkpoint: the eight sigma nodes of its scheduler config, no classifier-free guidance, reference image resized to an area of 1024², RGBA output.
- The default checkpoint is `OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit` at a pinned revision: the transformer and the text encoder are quantized to 8 bits, where the reference runs `Qwen/Qwen-Image-2.1-Turbo` in bfloat16. `--qwen-model` takes another repository or directory in a layout mflux reads.
- The seed feeds `mx.random`: it does not give the noise of the reference's `torch.Generator`.
- `infer_mlx.py` generates every normal map before loading Direct3D-V3 and then releases the editor, as it does for VecShape. The reference offloads the idle Qwen components to the CPU and alternates per image.
- With `--low-ram` the model is loaded again for every image, the text encoder is dropped once the prompt is encoded, and `TransformerBlockStreamer` gives each transformer block new lazy weights as soon as its output is evaluated, so one block (0.43 GB of the 7.6 GB transformer) is in memory at a time and is read again from the disk at the next step. It needs a checkpoint stored as it runs (not one that mflux quantizes while loading) and refuses any other.

**Low-RAM mode**

`--low-ram` has no counterpart in the reference. It changes where the weights live, not the arithmetic:

- Direct3D-V3: `checkpoint_mlx.BlockStreamer` gives each transformer block of a stage new lazy weights as soon as its output is evaluated, so the block is freed and read again from the disk at the next forward; the background remover is dropped once it has run.
- VecShape: the same streaming for its DiT, a 2 GB bound on the buffer cache and the image models dropped once the image is encoded (`low_ram` of `VecShapePipeline`, in the VecShape-mlx fork).
- Qwen-Image: see above.

**Weights and models**

- The default model is the mlx-forge pack (`<stage>.safetensors` + `<stage>_config.json` at the root); the upstream layout loads too.
- DINOv3 and BiRefNet are the mlx-vlm ports, reading the original checkpoints (`facebook/dinov3-vith16plus-pretrain-lvd1689m`, `ZhengPeng7/BiRefNet`).

## Validation

The oracle is always the reference code, executed: the upstream Python runs unmodified on the CPU in float32 (`tests/parity/_reference.py`), `flash_attn` is replaced by a stand-in on torch's `scaled_dot_product_attention`, and the two CUDA extensions are the upstream `.cu` sources compiled for the CPU (`tests/parity/cuda_stand_ins.py`). **The reference was never run in bfloat16 on CUDA**; no CUDA machine was involved.

### Unit level (`pytest tests`, float32, random weights unless noted)

| Unit | Result |
| --- | --- |
| `SparseDiT` forward, 4 configurations (released-like, padded RoPE, qkv bias without qk norm, camera head), equal-length-window branch | max abs < 1e-4 |
| `SparseDiT` forward, released 1.1 weights (512 stage), 3,000 tokens | max abs 1.8e-5 on an output in [-1, 1] |
| `sample_x0`, 3 to 10 steps, with and without CFG, timesteps on both CFG-interval bounds | max abs < 2e-4 |
| `torch.linspace` reproduction, 2 to 200 points | bit-identical |
| `prepare_image`, 4 image shapes including an empty alpha | bit-identical |
| bicubic antialiased resize, 5 size pairs | max abs < 5e-6 |
| `DINOv3FeatureExtractor`, small random DINOv3 with the ViT-H+ options | max abs < 2e-4 |
| `DINOv3FeatureExtractor`, released ViT-H+/16 weights, 512 px | max abs 4e-4, mean abs 6e-7 on features in [-41, 46] |
| voxel kernel (Metal) vs upstream kernel (CPU build), 3 shapes × 2 grids | identical voxel sets |
| `mesh_patches`, including the rescaling loop that enforces `max_tokens` | identical token coordinates |
| `sparse_mc_infer`, 5 sparse SDFs (closed, with holes, noisy, non-zero threshold) | identical vertices and faces |
| `fill_holes_torch`, edge limits from none to 0 (loops rejected, clipping stopped midway), non-manifold input | identical faces |
| `BackgroundRemover` vs the reference's BiRefNet in float32 (CPU), 3 images | alpha within 1/255 on every pixel, same foreground mask |

### Pipeline level (`tests/parity/compare_pipeline_pytorch.py`)

Reference pipeline and MLX pipeline on the same background-removed image (`assets/input_imgs/6_normal.png`), the same coarse mesh and the same injected noise, release 1.1 weights. Every denoiser forward and every stage mesh is recorded. Relative error is `‖mlx − ref‖ / ‖ref‖` on the denoiser output.

| Run | Reference | MLX | First forward | Last forward | Mesh |
| --- | --- | --- | --- | --- | --- |
| Stage 512, production settings: 15 steps, CFG 4, 11,758 tokens (30 forwards), from `assets/coarse_meshes/6.obj` | float32, CPU | float32 | 1.1e-6 | 2.1e-5 | 955,996 vs 955,998 vertices; nearest-vertex distance max 0.06 voxel |
| Same | float32, CPU | bfloat16 (as shipped) | 4.1e-3 | 3.5e-2 | 955,996 vs 955,100 vertices; nearest-vertex distance mean 0.08 voxel, max 6.5 voxels |
| Stage 1024 alone, 3 steps, CFG 4, 53,913 tokens (6 forwards), from the 512 mesh | float32, CPU | float32 | 2.4e-6 | 4.0e-6 | 3,613,262 vertices both; nearest-vertex distance max 0.01 voxel |
| Stage 1536 alone, 1 step, no CFG, 125,096 tokens (1 forward), from the 1024 mesh | float32, CPU | bfloat16 (as shipped) | 4.4e-3 | — | 7,679,512 vs 7,679,658 vertices; nearest-vertex distance mean 0.017 voxel, max 2.1 voxels |

Token coordinates are identical in every run.

About the bfloat16 row: bfloat16 keeps 8 significant bits, and the error grows smoothly with the steps, without a jump. For scale, the reference denoiser itself run in bfloat16 (`torch.autocast("cpu", bfloat16)`, first forward of the same run) is at 2.7e-3 from its own float32 output, against 4.1e-3 for MLX in bfloat16 (which also includes the bfloat16 DINOv3 encoder).

### Coarse mesh from VecShape

`infer_mlx.py --image assets/input_imgs/54.jpg --no-enhance --resolution 512`, with the VecShape MLX pack: the run completes (VecShape, then the 512 stage on 22,765 tokens) and writes a watertight mesh of 3,331,622 triangles whose front view matches the image. 29 min in all on an M2 Pro 32 GB, peak process footprint 30.4 GB. This is a smoke run: no reference pipeline was run on the same input, and the parity of VecShape itself is measured in its own repository.

### Qwen-Image normal map

`tests/parity/compare_qwen_image.py`: the diffusers pipeline (diffusers 0.43.0, `Qwen/Qwen-Image-2.1-Turbo` in bfloat16, torch 2.15 on the GPU of the Mac) against mflux, on `assets/input_imgs/54.jpg` with `assets/prompt_normal.txt`, 1280 × 1280, 8 steps. The same initial noise is injected on both sides. The reference runs unmodified except that its attention is computed by blocks of 1024 query rows, and that its text encoder runs in a process of its own so that the model fits in 32 GB. The resized input image, the image token positions and the sigmas are identical on both sides.

| MLX side | Latents, first step (relative error) | Latents, last step | Final RGB image, mean difference | PSNR |
| --- | --- | --- | --- | --- |
| 8-bit pack, as `infer_mlx.py` runs it | 1.3e-3 | 2.2e-2 | 2.5/255 (4.0% of values off by more than 8) | 36.2 dB |
| 8-bit pack, text embeddings of the reference | 1.2e-3 | 2.4e-2 | 2.3/255 (4.3%) | 35.8 dB |
| original bfloat16 transformer, text embeddings of the reference | 1.2e-3 | 1.3e-2 | 1.35/255 (1.3%) | 40.4 dB |

The error grows smoothly over the steps. The condition latents (VAE encoder: float32 in mflux, bfloat16 in the reference) differ by 1.4e-2 in all three runs.

The text embeddings differ more, mostly on the image tokens of the flat background:

| Text encoder | Image tokens (relative error) | Text tokens |
| --- | --- | --- |
| mflux, 8-bit pack | 0.38 | 3.6e-2 |
| mflux, original bfloat16 weights | 0.22 | 1.9e-2 |
| the reference itself, CPU against GPU, bfloat16 | 0.25 | 2.0e-2 |

With the original weights mflux is as far from the reference as the reference is from itself on another device, so this comparison shows no error in the encoder port; the 8-bit weights add to it. The first two rows of the previous table show that the effect on the image is small.

Memory and time of `direct3d/utils/qwen_mlx.py` on the same image, prompt and size, seed 2026, M2 Pro 32 GB:

| Mode | Image | Time | MLX peak: prompt encoding / denoising step / VAE decoding | Peak process footprint |
| --- | --- | --- | --- | --- |
| default | a normal map of the input figure (visual check) | 463 s, 47 s per step | 36.8 GB over the whole run | 40.0 GB (swapping) |
| `--low-ram` | **identical to the default, pixel for pixel** | 424 s, 45 s per step | 12.5 GB / 4.4 GB / 21.7 GB | 19.6 GB |

### Low-RAM mode, end to end

`infer_mlx.py --image assets/input_imgs/54.jpg --resolution 512` (VecShape, Qwen-Image, then the 512 stage on the normal map, 22,765 tokens), seed 2026, M2 Pro 32 GB. Both runs write a watertight mesh of 3,288,432 triangles, and **the two meshes are identical** (vertices and faces, bit for bit). No reference pipeline was run on this input.

| | VecShape and Direct3D-V3 resident, Qwen-Image in low-RAM mode | `--low-ram` on all three |
| --- | --- | --- |
| Total time | 2159 s | 2140 s |
| Peak process footprint | 35.5 GB | 19.9 GB |
| VecShape sampling (footprint, sampled every 10 s) | 13.0 GB | 4.1 GB |
| VecShape grid and mesh | 25.6 GB | 11.0 GB |
| Qwen-Image denoising | 5.5 GB | 5.7 GB |
| Direct3D-V3 512 stage | 15.4 GB | 6.7 GB |

The per-stage figures come from a 10 s sampler and miss short spikes. In low-RAM mode the peak of the run is the VAE decoding of the Qwen-Image step (MLX peak 21.7 GB), which this mode does not change.

`tests/test_qwen_mlx.py` checks block streaming on a small random transformer: same output as with resident weights over a cache-filling and a cache-reading pass, every block parameter replaced after use by a new array equal to the stored one, and a checkpoint not stored as it runs refused.

The 512 → 1024 cascade (`--image assets/input_imgs/6_normal.png --coarse-mesh assets/coarse_meshes/6.obj --resolution 1024`, 15 steps per stage, bfloat16 pack, 4,000,000 target triangles), with and without `--low-ram`: **identical meshes**, 2809 s against 2817 s, peak process footprint 19.5 GB against 25.8 GB. The simplified mesh is not watertight in either run; whether it was before simplification was not checked. This is a run of the MLX pipeline against itself, not against the reference.

### Gradio demo

`app_mlx.py --low-ram` with gradio 6.32.0, one generation requested through the demo's API with the settings of the run above (54.jpg, 512, normal map on, seed 2026, 4,000,000 target triangles): **the mesh is identical to the one `infer_mlx.py --low-ram` writes** (vertices and faces, bit for bit). 2336 s, while other programs were compiling on the machine; peak process footprint 23.7 GB (`/usr/bin/time -l`). The page was opened in a browser (layout, examples, empty viewer, no console error). `tests/test_app_mlx.py` checks that every step of a generation, its cancellation included, runs on the MLX thread.

A second session, without the normal map: one generation cancelled after 90 s, then 54.jpg and 6.png generated one after the other by the same server. Both meshes are identical, bit for bit, to those of `infer_mlx.py --no-enhance --low-ram` (3,331,622 and 1,724,018 triangles); peak process footprint 17.1 GB. A cancellation takes effect at the end of the running step of the generator, and the whole VecShape call is one step: the next generation waited for it (2785 s in all for 54.jpg), and `gradio_client` reports a timeout after 5 s although the request was received.

Not run: the PyTorch demo side by side, a generation started by hand from the page and shown in its viewer, the demo without `--low-ram`.

### Not verified

- The Qwen-Image step: more than one image and noise draw, the reference on CUDA or in float32, the original text encoder and transformer together on the MLX side.
- `--low-ram` at 1536, with several images in one `infer_mlx.py` call, and on a machine with less than 32 GB.

- The reference in bfloat16 on CUDA (its production dtype and device). The bfloat16 comparison above is against the float32 reference.
- Against the reference: the 1024 stage over its 15 production steps, the 1024 stage in bfloat16, the 1536 stage beyond one forward and the 1536 stage in float32: only the settings listed in the table were compared. No full 512 → 1024 → 1536 cascade was run end to end on either side.
- The CUDA builds of the two extensions: the oracle is the same source compiled for the CPU (floating-point contraction may differ on a GPU).
- Release 1.0 weights (depth 17, float16) and any quantized pack.
- `pyfqmr` simplification is the same library call on both sides and was not compared.

## Performance

Measured on a MacBook Pro M2 Pro, 32 GB, MLX 0.32.5, bfloat16 weights, example 6 of the repository.

| Stage | Tokens | Time per denoiser forward | Notes |
| --- | --- | --- | --- |
| 512 | 11,758 | 9.4 s (18.8 s per step with CFG) | full stage, 15 steps: 4 min 42 s; process footprint 14.3 GB over 6 steps with the three stages loaded |
| 1024 | 53,913 | 83 s (165 s per step with CFG); 143 s in float32 | full stage, 15 steps: 41 min; MLX peak 18.9 GB in float32 |
| 1536 | 125,096 | 349 s | MLX peak 19.4 GB; one forward measured |

A step inside the CFG interval costs two forwards (all 15 steps of the recorded 512 run: 30 forwards). At these rates the 1536 stage alone takes hours on this machine; a full cascade was not timed.
