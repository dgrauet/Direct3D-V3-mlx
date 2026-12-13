try:
    from .x0_prediction_sampler import sample_x0
except ModuleNotFoundError as error:
    # MLX: the Apple-Silicon install has no torch; use .x0_prediction_sampler_mlx.sample_x0.
    if error.name != "torch":
        raise

__all__ = ["sample_x0"]
