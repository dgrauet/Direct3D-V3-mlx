"""Qwen-Image normal-map step: the diffusers reference against mflux, stage by stage.

The two sides need different environments and do not fit in memory together, so each stage is one
process that writes a .npz file into --work; `report` compares them. Run by hand:

    encode    (torch)  prompt and image through the reference text encoder
    denoise   (torch)  reference VAE, transformer and scheduler, from the saved embeddings
    mlx       (mflux)  the MLX side; --embeds reference injects the reference embeddings
    report             numbers

`mlx --model` takes any directory mflux reads. mflux loads each component on its own, so a directory
that links the original transformer/ and the text_encoder/ of the 8-bit pack separates the effect of
quantization from the port; --name labels the run and --encode-only stops before the denoising loop.

The torch stages need `diffusers>=0.41.0` and a local copy of Qwen/Qwen-Image-2.1-Turbo
(--reference); `encode` reads only text_encoder/ and processor/, `denoise` only transformer/ and
vae/, so the two large components never have to be on the disk together. The initial noise is drawn
once with numpy and injected on both sides.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SIZE = 1280  # infer.py: width=1280, height=1280


def inputs(args):
    prompt = (REPO / "assets" / "prompt_normal.txt").read_text(encoding="utf-8").strip()
    with Image.open(args.image) as source:
        return source.copy(), prompt


def noise():
    """Packed (1, tokens, channels) latents."""
    return np.random.default_rng(2026).standard_normal((1, (SIZE // 16) ** 2, 64), dtype=np.float32)


def to_numpy(tensor):
    return tensor.detach().float().cpu().numpy()


def chunk_attention(rows=1024):
    """Compute F.scaled_dot_product_attention by blocks of query rows: same formula, less memory."""
    import torch
    import torch.nn.functional as F

    attend = F.scaled_dot_product_attention

    def chunked(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        length = query.shape[-2]
        if length <= rows or is_causal:
            return attend(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)
        parts = []
        for start in range(0, length, rows):
            mask = attn_mask
            if mask is not None and mask.shape[-2] == length:
                mask = mask[..., start:start + rows, :]
            parts.append(attend(query[..., start:start + rows, :], key, value, mask, dropout_p, False, **kwargs))
        return torch.cat(parts, dim=-2)

    F.scaled_dot_product_attention = chunked
    torch.nn.functional.scaled_dot_product_attention = chunked


def encode(args):
    import torch
    from diffusers import QwenImage21Pipeline

    chunk_attention()
    image, prompt = inputs(args)
    pipe = QwenImage21Pipeline.from_pretrained(
        args.reference, torch_dtype=torch.bfloat16, transformer=None, vae=None
    )
    pipe.text_encoder.to(args.device)
    captured = {}

    class Stop(Exception):
        pass

    # The pipeline's own preprocessing feeds encode_prompt; stop once it has returned.
    original = pipe.encode_prompt

    def capture(**kwargs):
        kwargs["device"] = torch.device(args.device)
        with torch.no_grad():
            embeds, mask, image_pad_mask = original(**kwargs)
        assert mask is None
        captured.update(embeds=to_numpy(embeds), image_pad_mask=image_pad_mask.cpu().numpy())
        captured["image"] = np.asarray(kwargs["image"][0])
        raise Stop

    pipe.encode_prompt = capture
    try:
        pipe(image=image, prompt=prompt, width=SIZE, height=SIZE)
    except Stop:
        pass
    np.savez(args.work / "ref_embeds.npz", **captured)
    print({name: value.shape for name, value in captured.items()})


def denoise(args):
    import torch
    from diffusers import QwenImage21Pipeline

    chunk_attention()
    image, prompt = inputs(args)
    saved = np.load(args.work / "ref_embeds.npz")
    dtype = torch.bfloat16
    pipe = QwenImage21Pipeline.from_pretrained(args.reference, torch_dtype=dtype, text_encoder=None)
    pipe.to(args.device)
    embeds = torch.from_numpy(saved["embeds"]).to(args.device, dtype)
    image_pad_mask = torch.from_numpy(saved["image_pad_mask"]).to(args.device)
    pipe.encode_prompt = lambda **kwargs: (embeds, None, image_pad_mask)

    steps = []
    record = {}
    prepare = pipe.prepare_latents

    def prepare_latents(*positional, **kwargs):
        latents, condition = prepare(*positional, **kwargs)
        record["condition"] = to_numpy(condition)
        return latents, condition

    pipe.prepare_latents = prepare_latents

    def on_step(pipe, index, timestep, tensors):
        steps.append(to_numpy(tensors["latents"]))
        print(f"step {index} {time.time() - start:.0f}s", flush=True)
        return tensors

    start = time.time()
    out = pipe(
        image=image, prompt=prompt, width=SIZE, height=SIZE, latents=torch.from_numpy(noise()),
        callback_on_step_end=on_step,
    ).images[0]
    out.save(args.work / "ref_image.png")
    np.savez(args.work / "ref_run.npz", latents=np.stack(steps), sigmas=to_numpy(pipe.scheduler.sigmas), **record)


def mlx(args):
    sys.path.insert(0, str(REPO))
    import mlx.core as mx

    from direct3d.utils.qwen_mlx import DEFAULT_QWEN_MODEL_ID, QwenImage21Editor

    image, prompt = inputs(args)
    name = f"mlx_{args.name}_{args.embeds}"
    steps = []
    record = {}

    class Encoded(Exception):
        pass

    class Recorder:
        def call_before_loop(self, seed, prompt, latents, config, **kwargs):
            if args.encode_only:
                raise Encoded
            record["start"] = np.array(latents.astype(mx.float32))
            record["sigmas"] = np.array(config.scheduler.sigmas.astype(mx.float32))

        def call_in_loop(self, t, seed, prompt, latents, config, time_steps):
            steps.append(np.array(latents.astype(mx.float32)))
            print(f"step {t}", flush=True)

    editor = QwenImage21Editor(args.model or DEFAULT_QWEN_MODEL_ID, low_ram=True)
    load = editor._load

    def patched():
        model = load()
        model.callbacks.register(Recorder())
        encode_prompt = model._encode_prompt

        def encode(prompt, images):
            if args.embeds == "reference":
                saved = np.load(args.work / "ref_embeds.npz")
                embeds = mx.array(saved["embeds"]).astype(mx.bfloat16)
                slots = mx.array(saved["image_pad_mask"][0].astype(bool))
            else:
                embeds, slots = encode_prompt(prompt, images)
            record["embeds"] = np.array(embeds.astype(mx.float32))
            record["image_pad_mask"] = np.array(slots)[None]
            record["image"] = np.asarray(images[0])
            return embeds, slots

        model._encode_prompt = encode
        encode_image = model.vae.encode

        def vae_encode(pixels):
            latents = encode_image(pixels)
            record["condition"] = np.array(latents.astype(mx.float32))
            return latents

        model.vae.encode = vae_encode
        return model

    editor._load = patched
    draw = mx.random.normal

    def normal(shape=(), *positional, **kwargs):
        if tuple(shape) != (1, 64, 1, SIZE // 16, SIZE // 16):
            return draw(shape, *positional, **kwargs)
        side = SIZE // 16
        return mx.array(noise().transpose(0, 2, 1).reshape(1, 64, 1, side, side))

    mx.random.normal = normal
    try:
        out = editor(image=image, prompt=prompt, width=SIZE, height=SIZE, seed=2026)
    except Encoded:
        np.savez(args.work / f"{name}.npz", **record)
        return
    out.save(args.work / f"{name}.png")
    np.savez(args.work / f"{name}.npz", latents=np.stack(steps), **record)


def error(port, reference):
    port, reference = port.astype(np.float64), reference.astype(np.float64)
    return f"relative {np.linalg.norm(port - reference) / np.linalg.norm(reference):.2e}, max {np.abs(port - reference).max():.3g}"


def report(args):
    ref_embeds = np.load(args.work / "ref_embeds.npz")
    ref = np.load(args.work / "ref_run.npz") if (args.work / "ref_run.npz").exists() else None
    for path in sorted(args.work.glob("mlx_*.npz")):
        name = path.stem
        port = np.load(path)
        print(f"== {name}")
        print("resized image identical:", np.array_equal(port["image"], ref_embeds["image"]))
        print("image slots identical:", np.array_equal(port["image_pad_mask"], ref_embeds["image_pad_mask"]))
        slots = ref_embeds["image_pad_mask"][0].astype(bool)
        for label, tokens in (("image", slots), ("text", ~slots)):
            print(f"{label} embeddings:", error(port["embeds"][0][tokens], ref_embeds["embeds"][0][tokens]))
        if ref is None or "latents" not in port:
            continue
        condition = port["condition"].reshape(1, 64, -1).transpose(0, 2, 1)
        print("condition latents:", error(condition, ref["condition"]))
        print("sigmas:", error(port["sigmas"], ref["sigmas"]))
        print("initial noise:", error(port["start"], noise()))
        for step, (a, b) in enumerate(zip(port["latents"], ref["latents"], strict=True)):
            print(f"latents after step {step}:", error(a, b))
        a = np.asarray(Image.open(args.work / f"{name}.png").convert("RGBA")).astype(np.float64)
        b = np.asarray(Image.open(args.work / "ref_image.png").convert("RGBA")).astype(np.float64)
        for label, channels in (("RGB", slice(0, 3)), ("alpha", slice(3, 4))):
            gap = np.abs(a[..., channels] - b[..., channels])
            psnr = 10 * np.log10(255**2 / np.mean(gap**2)) if gap.any() else np.inf
            print(f"image {label}: mean {gap.mean():.2f}/255, max {gap.max():.0f}, >8: {(gap > 8).mean():.2%}, PSNR {psnr:.1f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("encode", "denoise", "mlx", "report"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reference", help="Local directory of Qwen/Qwen-Image-2.1-Turbo")
    parser.add_argument("--image", type=Path, default=REPO / "assets" / "input_imgs" / "54.jpg")
    parser.add_argument("--embeds", choices=("own", "reference"), default="own")
    parser.add_argument("--model", help="mlx: checkpoint directory (default: the 8-bit pack)")
    parser.add_argument("--name", default="8bit", help="mlx: label of the run")
    parser.add_argument("--encode-only", action="store_true", help="mlx: stop before the denoising loop")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    {"encode": encode, "denoise": denoise, "mlx": mlx, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
