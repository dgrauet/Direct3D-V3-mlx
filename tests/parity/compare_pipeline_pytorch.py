"""Pipeline parity gate: the unmodified PyTorch reference pipeline against the MLX one.

Both pipelines get the same background-removed image, the same coarse mesh and the same
noise (drawn with numpy and injected on both sides). The script records what enters and
leaves the denoiser at every forward pass and the mesh of every stage, then reports the
differences.

The reference runs on the CPU in float32: no CUDA, so `torch.autocast("cuda")` is off and
the weights, which the reference loads in the checkpoint's inference dtype, are widened
back to float32 (they keep their bfloat16 rounding). Its three CUDA extensions are
replaced by `_reference.py` (flash_attn on torch's scaled_dot_product_attention) and
`cuda_stand_ins.py` (the upstream voxelization and hole-filling sources compiled for the
CPU). No upstream file is edited.

    python tests/parity/compare_pipeline_pytorch.py \
        --reference-model <upstream layout, FP32> --mlx-model <mlx-forge pack> \
        --image fg.png --coarse-mesh mesh.obj --resolution 512 --mlx-dtype float32

The reference records are cached in --out, so a second run with another --mlx-dtype only
runs the MLX side.
"""

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESOLUTIONS = (512, 1024, 1536)


def draw(seed, call, shape):
    """The k-th random draw of a run, identical on both sides."""
    return np.random.default_rng([seed, call]).standard_normal(shape, dtype=np.float32)


def run_reference(args, stages, steps, out):
    import torch

    import cuda_stand_ins
    from _reference import import_reference

    cuda_stand_ins.install()
    ref = import_reference("pipeline")
    pipe = ref.Direct3DV3Pipeline(
        args.reference_model, image_encoder=None, torch_dtype=None, revision=None, local_files_only=True, stages=stages
    )
    # float32 on the CPU, from the weights as the reference rounded them at load time.
    for _, denoiser in pipe._denoisers.values():
        denoiser.float()
    pipe._encoder.float()
    pipe.dtype = torch.float32
    # The only CUDA calls of the pipeline: device moves, the device context, autocast.
    pipe.to = lambda device: pipe
    pipe._encoder.to = lambda *a, **k: pipe._encoder
    pipe._encoder.cpu = lambda: pipe._encoder

    calls = [0]

    def randn(shape, *, dtype, device=None, generator=None):
        noise = torch.from_numpy(draw(args.seed, calls[0], tuple(shape))).to(dtype)
        calls[0] += 1
        return noise

    forwards = {stage: 0 for stage in stages}

    def hook(stage):
        def record(module, inputs, output):
            i = forwards[stage]
            if i == 0:
                np.save(out / f"ref_{stage}_coords.npy", inputs[1].numpy())
            np.save(out / f"ref_{stage}_in_{i:03d}.npy", inputs[0].float().numpy())
            np.save(out / f"ref_{stage}_out_{i:03d}.npy", output.float().numpy())
            forwards[stage] += 1

        return record

    for stage, (_, denoiser) in pipe._denoisers.items():
        denoiser.register_forward_hook(hook(stage))

    meshes = {}
    generate_stage = pipe._generate_stage

    def traced(vertices, faces, pixels, stage, *rest):
        result = generate_stage(vertices, faces, pixels, stage, *rest)
        meshes[stage] = result
        np.savez(out / f"ref_{stage}_mesh.npz", vertices=result[0].numpy(), faces=result[1].numpy())
        return result

    pipe._generate_stage = traced
    originals = torch.randn, torch.cuda.device, torch.autocast
    torch.randn = randn
    torch.cuda.device = lambda device: contextlib.nullcontext()
    torch.autocast = lambda *a, **k: contextlib.nullcontext()
    try:
        start = time.time()
        pipe(
            args.image, args.coarse_mesh, resolution=args.resolution, num_inference_steps=steps, seed=args.seed,
            guidance_scale=args.guidance_scale, max_tokens=args.max_tokens, target_faces=None, background_removed=True,
        )
        print(f"reference: {time.time() - start:.0f} s", flush=True)
    finally:
        torch.randn, torch.cuda.device, torch.autocast = originals
    (out / "ref_done.json").write_text(json.dumps({"forwards": forwards, "key": _key(args, steps)}))


class Recorder:
    """Wraps an MLX denoiser to record its inputs and outputs."""

    def __init__(self, denoiser, stage, out, tag):
        self.denoiser, self.stage, self.out, self.tag, self.forwards = denoiser, stage, out, tag, 0
        self.out_channels = denoiser.out_channels

    def __call__(self, latents, index, layout, timestep, cond):
        import mlx.core as mx

        output = self.denoiser(latents, index, layout, timestep, cond)
        if self.forwards == 0:
            np.save(self.out / f"{self.tag}_{self.stage}_coords.npy", np.array(index))
        np.save(self.out / f"{self.tag}_{self.stage}_in_{self.forwards:03d}.npy", np.array(latents.astype(mx.float32)))
        np.save(self.out / f"{self.tag}_{self.stage}_out_{self.forwards:03d}.npy", np.array(output.astype(mx.float32)))
        self.forwards += 1
        return output


def run_mlx(args, stages, steps, out, tag):
    import mlx.core as mx

    from direct3d.pipeline_mlx import Direct3DV3Pipeline

    pipe = Direct3DV3Pipeline(
        args.mlx_model, image_encoder=None, torch_dtype=None, revision=None, local_files_only=True, stages=stages
    )
    if args.mlx_dtype == "float32":
        for _, denoiser in pipe._denoisers.values():
            denoiser.set_dtype(mx.float32)
        pipe._encoder.set_dtype(mx.float32)
        pipe.dtype = mx.float32
    for stage, (config, denoiser) in list(pipe._denoisers.items()):
        pipe._denoisers[stage] = (config, Recorder(denoiser, stage, out, tag))

    class Injected:
        calls = 0

        def randn(self, shape, dtype):
            noise = mx.array(draw(args.seed, self.calls, tuple(shape))).astype(dtype)
            self.calls += 1
            return noise

    generate_stage = pipe._generate_stage

    def traced(vertices, faces, pixels, stage, *rest):
        result = generate_stage(vertices, faces, pixels, stage, *rest)
        np.savez(out / f"{tag}_{stage}_mesh.npz", vertices=result[0], faces=result[1])
        return result

    pipe._generate_stage = traced
    mx.reset_peak_memory()
    start = time.time()
    pipe(
        args.image, args.coarse_mesh, resolution=args.resolution, num_inference_steps=steps, seed=args.seed,
        guidance_scale=args.guidance_scale, max_tokens=args.max_tokens, target_faces=None, background_removed=True,
        generator=Injected(),
    )
    print(f"mlx ({args.mlx_dtype}): {time.time() - start:.0f} s, peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)


def _key(args, steps):
    return [str(args.image), str(args.coarse_mesh), args.resolution, steps, args.seed, args.max_tokens, args.guidance_scale]


def report(stages, out, tag):
    from scipy.spatial import cKDTree

    print(f"\n=== reference (float32, CPU) vs MLX ({tag}) ===")
    for stage in stages:
        if not (out / f"{tag}_{stage}_coords.npy").exists():
            continue
        a, b = np.load(out / f"ref_{stage}_coords.npy"), np.load(out / f"{tag}_{stage}_coords.npy")
        same = a.shape == b.shape and bool((a == b).all())
        print(f"stage {stage}: tokens {len(a)} / {len(b)}, coordinates identical: {same}")
        if not same:
            continue
        i = 0
        print("  forward   input rel   input max   output rel  output max  output sign agreement")
        while (out / f"ref_{stage}_out_{i:03d}.npy").exists() and (out / f"{tag}_{stage}_out_{i:03d}.npy").exists():
            row = []
            for kind in ("in", "out"):
                r = np.load(out / f"ref_{stage}_{kind}_{i:03d}.npy")
                m = np.load(out / f"{tag}_{stage}_{kind}_{i:03d}.npy")
                row += [np.linalg.norm(r - m) / np.linalg.norm(r), np.abs(r - m).max()]
            print(f"  {i:7d}   {row[0]:.2e}    {row[1]:.2e}    {row[2]:.2e}    {row[3]:.2e}    {(np.sign(r) == np.sign(m)).mean():.6f}")
            i += 1
        r, m = np.load(out / f"ref_{stage}_mesh.npz"), np.load(out / f"{tag}_{stage}_mesh.npz")
        print(f"  mesh: vertices {len(r['vertices'])} / {len(m['vertices'])}, faces {len(r['faces'])} / {len(m['faces'])}")
        if r["vertices"].shape == m["vertices"].shape and r["faces"].shape == m["faces"].shape:
            print(
                f"  same topology: {bool((r['faces'] == m['faces']).all())}, "
                f"vertex max delta {np.abs(r['vertices'] - m['vertices']).max():.2e} (unit cube)"
            )
        d1 = cKDTree(m["vertices"]).query(r["vertices"])[0]
        d2 = cKDTree(r["vertices"]).query(m["vertices"])[0]
        voxel = 1 / (stage - 1)
        print(
            f"  nearest-vertex distance, in voxels: mean {d1.mean() / voxel:.4f} / {d2.mean() / voxel:.4f}, "
            f"max {d1.max() / voxel:.2f} / {d2.max() / voxel:.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-model", required=True, help="Model directory in the upstream layout (FP32)")
    parser.add_argument("--mlx-model", required=True, help="mlx-forge pack, or the upstream layout")
    parser.add_argument("--image", type=Path, required=True, help="Background-removed RGBA image")
    parser.add_argument("--coarse-mesh", type=Path, required=True)
    parser.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=512)
    parser.add_argument("--only-stage", type=int, choices=RESOLUTIONS, help="Load and run this single stage")
    parser.add_argument("--steps", type=int, help="Override the step count of every stage")
    parser.add_argument("--guidance-scale", type=float, help="Override the CFG scale of every stage (1 = one forward per step)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-tokens", type=int, default=180_000)
    parser.add_argument("--mlx-dtype", choices=("float32", "native"), default="float32")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stages = (args.only_stage,) if args.only_stage else tuple(r for r in RESOLUTIONS if r <= args.resolution)
    if args.only_stage:
        args.resolution = args.only_stage
    tag = f"mlx_{args.mlx_dtype}"
    if not args.report_only:
        done = args.out / "ref_done.json"
        if not done.exists() or json.loads(done.read_text())["key"] != _key(args, args.steps):
            run_reference(args, stages, args.steps, args.out)
        run_mlx(args, stages, args.steps, args.out, tag)
    report(stages, args.out, tag)


if __name__ == "__main__":
    main()
