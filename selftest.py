"""Checks without models: adapter key mapping and merge math, and the 4-step grid inside the teacher's."""

import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent / "hook"))
import aft  # noqa: E402
from refine import fit  # noqa: E402

rng = np.random.default_rng(0)
A, B = rng.standard_normal((4, 16)).astype(np.float32), rng.standard_normal((8, 4)).astype(np.float32)
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "a.safetensors"
    prefix = "model.transformer.layers.3.self_attn.q_proj"
    save_file({f"{prefix}.lora_A": A, f"{prefix}.lora_B": B}, path, metadata={"scale": "0.5"})
    deltas = aft.lora_deltas(path)
assert list(deltas) == [f"{prefix}.weight"], deltas.keys()
assert np.allclose(deltas[f"{prefix}.weight"], 0.5 * B @ A)

# Every 4th node of the teacher's shifted 16-interval grid is a node of the student's 4-interval grid.
def grid(n, shift=3.0):
    u = np.linspace(1, 0, n + 1)
    return shift * u / (1 + (shift - 1) * u)

step = aft.TEACHER_STEPS // aft.STUDENT_STEPS
assert np.allclose(grid(aft.TEACHER_STEPS)[::step], grid(aft.STUDENT_STEPS))
# Recover a known per-channel correction on unseen frames, including a save/load round trip.
x = rng.standard_normal((256, 128, 5)).astype(np.float32)
y = x[..., 0] + 0.1 * x[..., 1] - 0.05 * x[..., 4]
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "refine.safetensors"
    save_file({"residual": fit(x[:192], y[:192])}, path)
    prediction = aft.correct(x[192:], aft.read_head(path))
    assert np.max(np.abs(prediction - y[192:])) < 0.002
    save_file({"residual": np.full((128, 5), np.nan, np.float32)}, path)
    with np.testing.assert_raises(ValueError):
        aft.read_head(path)
print("selftest ok")
