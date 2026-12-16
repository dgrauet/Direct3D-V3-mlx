"""The Gradio demo runs every MLX step on one thread, whichever thread asks for it."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("gradio")

import app_mlx  # noqa: E402


def test_generator_steps_run_on_the_mlx_thread():
    closed = []

    @app_mlx.on_mlx_thread
    def steps(count):
        try:
            for index in range(count):
                yield index, threading.current_thread().name
        finally:
            closed.append(threading.current_thread().name)

    # Gradio asks for each step from any thread of its pool.
    generator = steps(4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = [pool.submit(next, generator).result() for _ in range(4)]
        assert pool.submit(next, generator, None).result() is None
    app_mlx.MLX_THREAD.submit(lambda: None).result()

    assert [index for index, _ in items] == [0, 1, 2, 3]
    names = {name for _, name in items}
    assert len(names) == 1 and names.pop().startswith("mlx")
    assert len(closed) == 1 and closed[0].startswith("mlx")


def test_cancelled_generator_is_closed_on_the_mlx_thread():
    closed = []

    @app_mlx.on_mlx_thread
    def steps():
        try:
            yield 1
            yield 2
        finally:
            closed.append(threading.current_thread().name)

    generator = steps()
    assert next(generator) == 1
    generator.close()
    app_mlx.MLX_THREAD.submit(lambda: None).result()

    assert len(closed) == 1 and closed[0].startswith("mlx")


def test_lazy_weights_loaded_on_the_mlx_thread_are_evaluated_there(tmp_path):
    import mlx.core as mx

    path = str(tmp_path / "weights.safetensors")
    mx.save_safetensors(path, {"weight": mx.ones((4, 4))})
    lazy = app_mlx.MLX_THREAD.submit(lambda: mx.load(path)["weight"]).result()

    @app_mlx.on_mlx_thread
    def steps():
        value = lazy @ lazy
        mx.eval(value)
        yield value.sum().item()

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(next, steps()).result() == 64.0
