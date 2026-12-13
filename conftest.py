"""Root pytest conftest for the MLX test suites.

CI runs on virtualized macOS runners where Metal may be unavailable;
fall back to the MLX CPU backend so the unit suite still runs there.
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "tests" / "parity"))

if not mx.metal.is_available():
    mx.set_default_device(mx.cpu)
