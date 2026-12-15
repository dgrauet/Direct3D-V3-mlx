import argparse
from pathlib import Path

import mlx.core as mx
from PIL import Image

from direct3d.pipeline_mlx import Direct3DV3Pipeline
from direct3d.pipeline_mlx import DEFAULT_MAX_TOKENS, DEFAULT_MODEL_ID, DEFAULT_TARGET_FACES, RESOLUTIONS
from direct3d.utils.inputs_mlx import DEFAULT_VECSHAPE_MODEL_ID, generate_coarse_mesh, load_vecshape
from direct3d.utils.qwen_mlx import DEFAULT_QWEN_MODEL_ID

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def load_qwen_editor(device, model=DEFAULT_QWEN_MODEL_ID, low_ram=False):
    # MLX: diffusers' QwenImage21Pipeline is replaced by its community MLX port in mflux (optional
    # install). There is no CPU offload with unified memory; low_ram streams the transformer blocks.
    from direct3d.utils.qwen_mlx import QwenImage21Editor

    return QwenImage21Editor(model, low_ram=low_ram)


def generate_reference_image(editor, image, seed, device, *, prompt_filename="prompt_normal.txt"):
    prompt_path = Path(__file__).resolve().parent / "assets" / prompt_filename
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    # MLX: the seed feeds mx.random, which does not draw the noise of a torch.Generator.
    return editor(image=image, prompt=prompt, width=1280, height=1280, seed=seed)


def generate_clay_render(editor, image, seed, device):
    return generate_reference_image(editor, image, seed, device, prompt_filename="prompt.txt")


def input_pairs(image, coarse, output):
    if image.is_dir():
        if coarse is not None and not coarse.is_dir():
            raise ValueError(
                "For an image directory, supply a coarse mesh directory with matching .obj stems."
            )
        images = sorted(p for p in image.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"No images found in {image}")
        pairs = [
            (p, coarse / f"{p.stem}.obj" if coarse is not None else None, output / f"{p.stem}.glb")
            for p in images
        ]
    else:
        pairs = [(image, coarse, output)]
    outputs = set()
    for source, mesh, dest in pairs:
        if not source.is_file():
            raise FileNotFoundError(source)
        if mesh is not None and not mesh.is_file():
            raise FileNotFoundError(mesh)
        if dest.suffix.lower() not in {".obj", ".glb", ".ply"}:
            raise ValueError("Choose an OBJ, GLB or PLY output filename.")
        resolved = dest.resolve()
        if resolved in outputs or resolved == source.resolve() or (mesh is not None and resolved == mesh.resolve()):
            raise ValueError(f"Conflicting output path: {dest}")
        outputs.add(resolved)
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Generate a 3D mesh from a reference image.")
    parser.add_argument(
        "--model", help=f"Hugging Face repository ID or local model directory (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--vecshape-model", default=DEFAULT_VECSHAPE_MODEL_ID,
        help="VecShape Hub repository ID or local model directory for coarse mesh generation (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Run a single stage from a local safetensors checkpoint"
    )
    parser.add_argument("--image", "--infer_path", type=Path, required=True, help="Input image or directory")
    parser.add_argument(
        "--coarse-mesh", type=Path,
        help="Use an aligned OBJ, GLB or PLY (or a matching OBJ directory) with the supplied image, skipping VecShape and Qwen",
    )
    parser.add_argument(
        "--no-enhance", action="store_true",
        help="Use the original image for Direct3D-V3. By default, when generating a coarse mesh, "
             "Qwen-Image-2.1-Turbo produces a surface normal map under the Qwen Research License.",
    )
    # MLX: the reference always loads "Qwen/Qwen-Image-2.1-Turbo".
    parser.add_argument(
        "--qwen-model", default=DEFAULT_QWEN_MODEL_ID,
        help="Qwen-Image-2.1-Turbo Hub repository ID or local directory, in a layout mflux reads (default: %(default)s)",
    )
    # MLX: no counterpart in the reference, which keeps idle models on the CPU.
    parser.add_argument(
        "--low-ram", action="store_true",
        help="Stream the transformer blocks of VecShape, Qwen-Image and Direct3D-V3 from the disk, one in "
             "memory at a time, and release each auxiliary model once it has run. Same arithmetic, less memory.",
    )
    parser.add_argument("--output", type=Path, help="Output mesh or batch output directory")
    parser.add_argument("--resolution", "--voxel_size", type=int, choices=RESOLUTIONS, default=1024)
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        help="One step count for all Direct3D-V3 stages or one per active resolution in ascending order",
    )
    parser.add_argument(
        "--cfg",
        "--guidance-scale",
        nargs="+",
        type=float,
        help="One CFG scale for all Direct3D-V3 stages or one per active resolution in ascending order",
    )
    for stage in RESOLUTIONS:
        parser.add_argument(f"--steps-{stage}", type=int, help=f"Override the step count for {stage} only")
        parser.add_argument(f"--cfg-{stage}", type=float, help=f"Override the CFG scale for {stage} only")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help="Maximum sparse tokens per stage (default: %(default)s). Lower this if you run out of GPU memory. "
             "The mesh may lose fine surface detail.",
    )
    parser.add_argument(
        "--mc-threshold", "--mc_threshold", type=float, help="Override the threshold for every stage"
    )
    clean = parser.add_mutually_exclusive_group()
    clean.add_argument(
        "--clean",
        action="store_const",
        const=DEFAULT_TARGET_FACES,
        dest="target_faces",
        help="Use the default final target of %(const)s triangles",
    )
    clean.add_argument("--target-faces", type=int, help="Custom final triangle budget")
    clean.add_argument(
        "--no-simplify",
        action="store_const",
        const=None,
        dest="target_faces",
        help="Keep all final triangles",
    )
    parser.set_defaults(target_faces=DEFAULT_TARGET_FACES)
    # MLX: kept for command-line compatibility; MLX runs on the Apple-Silicon GPU.
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    stages = (args.resolution,) if args.checkpoint else tuple(r for r in RESOLUTIONS if r <= args.resolution)

    def stage_values(option):
        shared = getattr(args, option)
        values = {}
        if shared:
            if len(shared) == 1:
                values = dict.fromkeys(stages, shared[0])
            elif len(shared) == len(stages):
                values = dict(zip(stages, shared))
            else:
                parser.error(f"--{option} expects one value or one per active stage {stages}.")
        for stage in stages:
            override = getattr(args, f"{option}_{stage}")
            if override is not None:
                values[stage] = override
        return values

    steps = stage_values("steps")
    guidance = stage_values("cfg")
    output = args.output or Path("output" if args.image.is_dir() else "output.glb")
    try:
        pairs = input_pairs(args.image, args.coarse_mesh, output)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    vecshape = load_vecshape(args.vecshape_model, args.device, args.low_ram) if args.coarse_mesh is None else None
    editor = (
        load_qwen_editor(args.device, args.qwen_model, args.low_ram)
        if vecshape is not None and not args.no_enhance
        else None
    )
    # MLX: unified memory. The reference keeps VecShape on the CPU while Direct3D-V3 holds the GPU;
    # here both would share the same RAM, so every coarse mesh is generated first and VecShape is
    # released before the Direct3D-V3 weights are loaded. The same holds for the Qwen editor, which
    # the reference offloads to the CPU between its components.
    coarse_meshes = {}
    if vecshape is not None:
        for image, _, _ in pairs:
            print(f"Generating coarse mesh with VecShape: {image}", flush=True)
            coarse_meshes[image] = generate_coarse_mesh(vecshape, image, args.seed)
        del vecshape
        mx.clear_cache()
    reference_images = {}
    if editor is not None:
        for image, _, _ in pairs:
            print(f"Generating surface normal map with Qwen-Image-2.1-Turbo: {image}", flush=True)
            with Image.open(image) as original:
                reference_images[image] = generate_reference_image(editor, original, args.seed, args.device)
        del editor
        mx.clear_cache()
    if args.checkpoint is None:
        pipe = Direct3DV3Pipeline.from_pretrained(args.model or DEFAULT_MODEL_ID, low_ram=args.low_ram)
    else:
        pipe = Direct3DV3Pipeline.from_single_file(
            args.checkpoint, resolution=args.resolution, config_repo=args.model, low_ram=args.low_ram
        )
    pipe.to(args.device)
    for image, coarse, dest in pairs:
        reference_image = reference_images.get(image, image)
        if image in coarse_meshes:
            coarse = coarse_meshes[image]
        result = pipe(
            reference_image,
            coarse,
            resolution=args.resolution,
            num_inference_steps=steps,
            guidance_scale=guidance,
            seed=args.seed,
            max_tokens=args.max_tokens,
            mc_threshold=args.mc_threshold,
            target_faces=args.target_faces,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        result.export(dest)
        print(f"{dest} ({len(result.faces):,} triangles)", flush=True)


if __name__ == "__main__":
    main()
