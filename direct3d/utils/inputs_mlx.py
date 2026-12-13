"""Generate coarse mesh conditioning with VecShape."""

DEFAULT_VECSHAPE_MODEL_ID = "wushuang98/VecShape"


def load_vecshape(model, device):
    # MLX: VecShape (https://github.com/DreamTechAI/VecShape) is a separate PyTorch/CUDA model
    # that has no MLX port yet, and neither has the Qwen-Image normal-map step that the
    # reference chains after it.
    raise SystemExit(
        "Generating a coarse mesh requires VecShape, which has no MLX port yet. "
        "Pass an aligned coarse mesh with --coarse-mesh."
    )


def generate_coarse_mesh(vecshape, image, seed):
    raise NotImplementedError("VecShape has no MLX port yet.")
