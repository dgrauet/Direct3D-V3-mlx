"""Launch the Direct3D-V3 MLX demo from the repository root with python app_mlx.py."""

import argparse
import contextvars
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
from PIL import Image

from direct3d.pipeline_mlx import Direct3DV3Pipeline
from direct3d.pipeline_mlx import DEFAULT_MAX_TOKENS, DEFAULT_MODEL_ID, DEFAULT_TARGET_FACES, RESOLUTIONS
from direct3d.utils.inputs_mlx import DEFAULT_VECSHAPE_MODEL_ID, generate_coarse_mesh, load_vecshape
from direct3d.utils.qwen_mlx import DEFAULT_QWEN_MODEL_ID
from infer_mlx import generate_reference_image, load_qwen_editor

ASSETS = Path(__file__).resolve().parent / "assets"
TEASER = ASSETS / "demo" / "paper-teaser.webp"
STYLES = ASSETS / "demo" / "app.css"
VIEWER = ASSETS / "demo" / "mesh-viewer.js"
GRADIO_MAJOR = int(gr.__version__.split(".")[0])
EXAMPLE_IMAGES = (
    "6.png", "44.png", "64.png", "69.webp", "88.png", "89.png",
    "2.webp", "16.png", "41.png", "11.webp", "54.jpg", "75.jpg",
)

# MLX: a lazy array (the weights that mx.load maps, among others) can only be evaluated by the thread
# that created it, and Gradio runs each event, and each step of a generator, on any thread of its
# pool. The models are therefore loaded and run on this single thread.
MLX_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def on_mlx_thread(function):
    """Run a generator function step by step on MLX_THREAD, in the context of the caller."""
    done = object()

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        context = contextvars.copy_context()
        steps = function(*args, **kwargs)
        try:
            while (item := MLX_THREAD.submit(context.run, next, steps, done).result()) is not done:
                yield item
        finally:
            # A cancelled event leaves its current step running; the generator is closed after it.
            MLX_THREAD.submit(context.run, steps.close)

    return wrapper


def build_demo(pipeline, vecshape, *, editor=None):
    defaults = pipeline.sampling_defaults
    if editor is None:
        print("Loading Qwen-Image-2.1-Turbo", flush=True)
        editor = load_qwen_editor(pipeline.device)
    examples = [ASSETS / "input_imgs" / name for name in EXAMPLE_IMAGES]
    thumbnails = []
    for path in examples:
        with Image.open(path) as source:
            source.thumbnail((256, 192), Image.Resampling.LANCZOS)
            thumbnails.append(source.convert("RGBA"))

    def load_example(event: gr.SelectData):
        with Image.open(examples[event.index]) as source:
            return source.copy(), None, None

    @on_mlx_thread
    def generate(
        image, enhance, resolution, seed, simplify, target_faces, max_tokens,
        steps_512, cfg_512, steps_1024, cfg_1024, steps_1536, cfg_1536,
        progress=gr.Progress(track_tqdm=True),
    ):
        if image is None:
            raise gr.Error("Upload an image or select an example.")
        seed = int(seed)
        stage_steps = {}
        stage_cfg = {}
        for stage, count, cfg in (
            (512, steps_512, cfg_512),
            (1024, steps_1024, cfg_1024),
            (1536, steps_1536, cfg_1536),
        ):
            if stage > resolution:
                break
            stage_steps[stage] = defaults[stage][0] if count is None else int(count)
            if cfg is not None:
                stage_cfg[stage] = cfg

        status = "Generating coarse mesh with VecShape…"
        print(status, flush=True)
        yield None, None
        progress(None, desc=status)
        coarse = generate_coarse_mesh(vecshape, image, seed)
        reference = image
        if enhance:
            progress(None, desc="Generating surface normal map with Qwen-Image-2.1-Turbo")
            reference = generate_reference_image(editor, image, seed, pipeline.device)
        progress(0, desc="Removing image background")
        cutout = pipeline.remove_background(reference)
        yield cutout, gr.skip()
        progress(None, desc="Preparing Direct3D-V3 geometry")
        mesh = pipeline(
            cutout, coarse, background_removed=True, resolution=resolution,
            num_inference_steps=stage_steps, guidance_scale=stage_cfg, seed=seed,
            target_faces=int(target_faces) if simplify else None, max_tokens=max_tokens,
        )
        progress(None, desc="Exporting GLB")
        with TemporaryDirectory(prefix="direct3d-") as directory:
            output = Path(directory) / "generated.glb"
            mesh.export(output)
            cached = download.move_resource_to_block_cache(output)
        yield gr.skip(), cached

    # Gradio 6 moved custom styles from Blocks to launch.
    block_style = {"css_paths": [STYLES]} if GRADIO_MAJOR < 6 else {}
    gallery_tools = {"show_download_button": False} if GRADIO_MAJOR < 6 else {"buttons": []}
    ui_event = {"api_name": False} if GRADIO_MAJOR < 6 else {"api_visibility": "private"}
    with gr.Blocks(title="Direct3D-V3", delete_cache=(3600, 3600), **block_style) as demo:
        gr.HTML(f"""
          <header class="paper-banner">
            <img class="paper-art" src="gradio_api/file={TEASER.as_posix()}"
                 alt="A scene assembled from meshes generated by Direct3D-V3">
            <div class="paper-info">
              <p class="paper-venue">ACM Transactions on Graphics · SIGGRAPH Asia 2026</p>
              <h1>Direct3D-V3</h1>
              <p class="paper-title">Latent-Free Diffusion Transformers in the Native Voxel Domain</p>
              <p class="paper-authors">Shuang Wu, Jiachen Qian, Youtian Lin, Feihu Zhang,
                 Philip Torr, Yao Yao, and Xun Cao</p>
              <nav class="paper-links" aria-label="Project links">
                <a class="paper-link" href="https://dreamtechai.github.io/Direct3D-V3/"
                   target="_blank" rel="noopener noreferrer">Project Page ↗</a>
                <a class="paper-link" href="https://dl.acm.org/doi/10.1145/3842524"
                   target="_blank" rel="noopener noreferrer">Paper ↗</a>
                <a class="paper-link" href="https://github.com/DreamTechAI/Direct3D-V3"
                   target="_blank" rel="noopener noreferrer">GitHub ↗</a>
              </nav>
            </div>
          </header>
        """, elem_id="paper-header")

        with gr.Column(elem_id="examples-strip"):
            gr.Markdown("## Examples")
            gallery = gr.Gallery(
                thumbnails, label="Example images", show_label=False, columns=6, rows=2,
                height="auto", object_fit="contain", allow_preview=False, interactive=False,
                format="webp", elem_id="example-gallery", **gallery_tools,
            )

        with gr.Row(equal_height=False, elem_id="generation-workspace"):
            with gr.Column(scale=5, min_width=300, variant="panel", elem_classes="work-panel"):
                gr.Markdown("## Inputs")
                with gr.Row():
                    image = gr.Image(
                        type="pil", label="Input image", image_mode=None, format="png", sources=["upload"],
                        height=192, min_width=125,
                    )
                    foreground = gr.Image(
                        type="pil", label="Direct3D-V3 reference (background removed)", image_mode="RGBA", format="png",
                        interactive=False, height=192, min_width=125,
                    )
                enhance = gr.Checkbox(
                    value=True, label="Enhance image with Qwen Turbo",
                    info="Generate a surface normal map for Direct3D-V3. VecShape always uses the original image. "
                         "[Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE)",
                )
                resolution = gr.Radio(list(RESOLUTIONS), value=1024, label="Output resolution")
                with gr.Accordion("Sampling and mesh options", open=False):
                    stage_inputs = []
                    for stage in RESOLUTIONS:
                        steps, cfg = defaults[stage]
                        with gr.Row():
                            stage_inputs.append(gr.Number(
                                label=f"{stage} steps", precision=0, minimum=1, value=steps,
                            ))
                            stage_inputs.append(gr.Number(label=f"{stage} CFG", minimum=0, value=cfg))
                    with gr.Row():
                        seed = gr.Number(value=2026, precision=0, label="Seed")
                        max_tokens = gr.Number(
                            value=DEFAULT_MAX_TOKENS, minimum=1, precision=0, label="Maximum tokens per stage",
                            info="If you run out of GPU memory, try a lower value. The mesh may lose fine surface detail.",
                        )
                    simplify = gr.Checkbox(value=True, label="Simplify mesh")
                    target_faces = gr.Slider(
                        100_000, 5_000_000, step=1, value=DEFAULT_TARGET_FACES, label="Target triangles",
                    )
                    simplify.change(
                        lambda enabled: gr.Slider(interactive=enabled), inputs=simplify, outputs=target_faces,
                        queue=False, show_progress="hidden", **ui_event,
                    )
                submit = gr.Button("Generate", variant="primary", elem_id="generate-mesh")

            with gr.Column(scale=7, min_width=300, variant="panel", elem_classes="work-panel"):
                gr.Markdown("## Mesh viewer")
                gr.HTML("<direct3d-mesh-viewer></direct3d-mesh-viewer>", elem_id="mesh-viewer")
                download = gr.File(label="Download GLB", interactive=False, height=80)

        demo.load(fn=None, js=VIEWER.read_text(encoding="utf-8"), **ui_event)
        download.change(
            fn=None, inputs=download, js="""(file) => {
                const viewer = document.querySelector("direct3d-mesh-viewer");
                if (viewer) viewer.setAttribute("src", file?.url || "");
            }""", **ui_event,
        )
        results = [foreground, download]
        job = submit.click(
            generate, [image, enhance, resolution, seed, simplify, target_faces, max_tokens, *stage_inputs],
            results, concurrency_limit=1, api_name="generate", show_progress_on=[download],
        )
        gallery.select(
            load_example, outputs=[image, *results], cancels=[job],
            queue=False, show_progress="hidden", **ui_event,
        )
        gr.on(
            triggers=[image.upload, image.clear, enhance.input],
            fn=lambda: (None, None), outputs=results, cancels=[job],
            queue=False, show_progress="hidden", **ui_event,
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch the Direct3D-V3 mesh generation demo.")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_ID,
        help="Hugging Face repository ID or local model directory (default: %(default)s)",
    )
    parser.add_argument(
        "--vecshape-model", default=DEFAULT_VECSHAPE_MODEL_ID,
        help="VecShape Hub repository ID or local model directory (default: %(default)s)",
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
    # MLX: kept for command-line compatibility; MLX runs on the Apple-Silicon GPU.
    parser.add_argument("--device", default="mps")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    def load_models():
        vecshape = load_vecshape(args.vecshape_model, args.device, args.low_ram)
        pipeline = Direct3DV3Pipeline.from_pretrained(args.model, low_ram=args.low_ram).to(args.device)
        print("Loading Qwen-Image-2.1-Turbo", flush=True)
        editor = load_qwen_editor(args.device, args.qwen_model, args.low_ram)
        return vecshape, pipeline, editor

    vecshape, pipeline, editor = MLX_THREAD.submit(load_models).result()
    launch_style = {"css_paths": [STYLES]} if GRADIO_MAJOR >= 6 else {}
    build_demo(pipeline, vecshape, editor=editor).queue().launch(
        server_name=args.host, server_port=args.port, allowed_paths=[str(TEASER)], **launch_style,
    )


if __name__ == "__main__":
    main()
