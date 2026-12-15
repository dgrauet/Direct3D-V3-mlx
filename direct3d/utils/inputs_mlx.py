"""Generate coarse mesh conditioning with VecShape."""

import trimesh

# MLX: the converted weights (mlx-forge pack) of "wushuang98/VecShape".
DEFAULT_VECSHAPE_MODEL_ID = "dgrauet/vecshape-mlx"


def load_vecshape(model, device, low_ram=False):
    try:
        # MLX: the MLX port of VecShape lives in the dgrauet/VecShape-mlx fork.
        from vecshape.pipeline_mlx import VecShapePipeline
    except ModuleNotFoundError as error:
        if error.name not in ("vecshape", "vecshape.pipeline_mlx"):
            raise
        raise SystemExit(
            "Generating a coarse mesh requires the MLX port of VecShape. Run "
            "'pip install --no-deps git+https://github.com/dgrauet/VecShape-mlx.git' and "
            "'pip install opencv-python-headless', or pass an aligned coarse mesh with --coarse-mesh."
        ) from error

    if low_ram:
        # MLX: no counterpart in the reference; needs a VecShape-mlx that has the option.
        return VecShapePipeline.from_pretrained(model, low_ram=True).to(device)
    return VecShapePipeline.from_pretrained(model).to(device)


def generate_coarse_mesh(vecshape, image, seed):
    mesh = vecshape(image=image, seed=seed)
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
