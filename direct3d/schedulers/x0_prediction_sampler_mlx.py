import mlx.core as mx
import numpy as np
from tqdm import tqdm


def _linspace(start, end, steps):
    """torch.linspace in float32, as float32 scalars.

    MLX: the timesteps stay numpy float32 scalars and enter MLX expressions as Python floats, so
    that they are weak in type promotion like torch's 0-d tensors (a float32 MLX array would
    promote the bfloat16 latents to float32).
    """
    # The step is rounded to float32, each value is then formed without intermediate rounding
    # (bit-identical to torch's CPU kernel for 2 to 200 points, see tests/parity).
    step = float(np.float32((end - start) / (steps - 1)))
    halfway = steps // 2
    return [
        np.float32(start + step * i) if i < halfway else np.float32(end - step * (steps - i - 1))
        for i in range(steps)
    ]


def sample_x0(
    model,
    latents_index,
    cond: mx.array,
    generator,
    *,
    patch_size,
    steps,
    guidance_scale,
    cfg_interval,
    resolution: int | None = None,
    clamp_range: tuple[float, float] = (-1.0, 1.0),
    on_sampling_step=None,
):
    # MLX: `generator` is an object with a `randn(shape, dtype)` method (see pipeline_mlx.Generator).
    clamp_min, clamp_max = clamp_range
    if not clamp_min <= clamp_max:
        raise ValueError("clamp_range requires a lower bound less than or equal to its upper bound.")
    # The entry script passes a float32 image into sample() inside CUDA autocast.
    latents = generator.randn((len(latents_index), patch_size**3 * model.out_channels), mx.float32)
    layout = [slice(0, len(latents_index))]
    uncond = mx.zeros_like(cond) if guidance_scale > 1 else None
    timesteps = _linspace(0.0, 1.0, steps + 1)
    desc = "Diffusion sampling"
    if resolution is not None:
        desc = f"Sampling {resolution}³"
    for i in tqdm(range(steps), desc=f"{desc} shape={tuple(latents.shape)}"):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        timestep = mx.array([float(t)], dtype=mx.float32).astype(latents.dtype)
        x_cond = model(latents, latents_index, layout, timestep, cond)
        if uncond is not None:
            x_uncond = model(latents, latents_index, layout, timestep, uncond)
            low, high = cfg_interval
            interval_mask = (t < np.float32(high)) & ((low == 0) | (t > np.float32(low)))
            cfg_scale_interval = guidance_scale if interval_mask else 1.0
            output = x_uncond + cfg_scale_interval * (x_cond - x_uncond)
        else:
            output = x_cond
        output = mx.clip(output, clamp_min, clamp_max)
        noise = generator.randn(output.shape, output.dtype)
        latents = output * float(t_next) + float(1 - t_next) * noise
        mx.eval(latents)
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents
