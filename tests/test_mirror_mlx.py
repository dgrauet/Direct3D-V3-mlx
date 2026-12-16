"""Every `*_mlx.py` file mirrors the upstream file next to it.

Parsed with `ast`, no import: each class, method and function of the upstream file must
exist in the port under the same name, in the same order (`forward` becomes `__call__`).
The port may hold extra definitions (the ports of library and CUDA-extension code).
"""

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAIRS = [
    "direct3d/pipeline",
    "direct3d/models/checkpoint",
    "direct3d/models/decoder",
    "direct3d/models/image_encoder",
    "direct3d/models/sparse_atten",
    "direct3d/models/sparse_dit",
    "direct3d/schedulers/x0_prediction_sampler",
    "direct3d/utils/fill_holes",
    "direct3d/utils/image",
    "direct3d/utils/inputs",
    "direct3d/utils/mesh",
    "direct3d/utils/sparse_mc",
    "direct3d/utils/voxelization",
    "infer",
    "app",
]


def outline(path):
    names = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            names.append(node.name)
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    names.append(f"{node.name}.{'__call__' if item.name == 'forward' else item.name}")
    return names


@pytest.mark.parametrize("stem", PAIRS)
def test_port_mirrors_upstream(stem):
    upstream = outline(REPO / f"{stem}.py")
    port = outline(REPO / f"{stem}_mlx.py")
    missing = [name for name in upstream if name not in port]
    assert not missing, f"{stem}_mlx.py misses {missing}"
    order = [name for name in port if name in upstream]
    assert order == upstream, f"{stem}_mlx.py does not keep the upstream order"
