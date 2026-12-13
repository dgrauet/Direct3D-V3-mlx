try:
    from .pipeline import Direct3DV3Pipeline
except ModuleNotFoundError as error:
    # MLX: the Apple-Silicon install has no torch; use direct3d.pipeline_mlx.Direct3DV3Pipeline.
    if error.name not in ("torch", "torchvision"):
        raise

__all__ = ["Direct3DV3Pipeline"]
