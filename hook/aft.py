"""Patches for the upstream MLX DiT worker, switched on by environment variables.

AFT_RECORD=DIR     save each DiT window's inputs and the teacher's states at the 4-step grid nodes
AFT_EXTRA_SEEDS=N  also render each window with N more noise seeds and save those (recording only)
AFT_STEPS, AFT_SAMPLER  override the solver the pipeline asks for (16/ab3 when recording)
AFT_LORA=FILE      add a trained adapter to the DiT backbone when it loads
AFT_REFINE=FILE    correct newly generated frames with the optional f4 residual head
AFT_TIMES=FILE     append one JSON line per DiT window with its seconds and NFE
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

TEACHER_STEPS = 16  # AB3 intervals; the student's 4 Euler nodes are every 4th node of this grid
STUDENT_STEPS = 4


def lora_deltas(path):
    """{checkpoint weight key: float32 delta} from an adapter written by train.py."""
    from safetensors import safe_open

    with safe_open(path, "numpy") as f:
        scale = float(f.metadata()["scale"])
    tensors = load_file(path)
    return {
        key.removesuffix(".lora_A") + ".weight": scale * (tensors[key.removesuffix("A") + "B"] @ value)
        for key, value in tensors.items()
        if key.endswith(".lora_A")
    }


def condition_key(condition):
    return hashlib.sha1(json.dumps(condition, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def features(dit, generate, ids, condition, reference, **kwargs):
    """Reuse the four MLX predictions. Original reference and overlap rows stay untouched."""
    import mlx.core as mx

    predictions = []
    forward = dit.forward

    def capture(*args):
        value = forward(*args)
        predictions.append(value)
        return value

    dit.forward = capture
    try:
        latent, info = generate(dit, ids, condition, reference, **kwargs)
    finally:
        dit.forward = forward
    if len(predictions) != STUDENT_STEPS or info["sampler"] != "euler":
        raise ValueError("The f4 residual head needs four Euler passes at scale 1")
    new = slice(len(reference), len(latent))
    x = mx.stack([latent[new]] + [v[new].astype(mx.float32) for v in predictions], axis=-1)
    return latent, info, x


def read_head(path):
    weights = load_file(path)["residual"]
    if weights.shape != (128, 5) or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError("Invalid LvW-Music-f4 residual head")
    return weights


def correct(x, weights):
    return x[..., 0] + (x * weights).sum(axis=-1)


def install():
    import mlx.core as mx
    from acemusic.backend.mlx import dit as D

    default_sampler = getattr(D, "DEFAULT_SAMPLER", "ab3")
    record = os.environ.get("AFT_RECORD")
    refine = os.environ.get("AFT_REFINE")
    extra = int(os.environ.get("AFT_EXTRA_SEEDS", "0"))
    times = os.environ.get("AFT_TIMES")
    orig_ab3, orig_generate, orig_init = D.ab3, D.AceMusicFlashDiT.generate, D.AceMusicFlashDiT.__init__
    last = {}

    def ab3(initial, grid, velocity, update):
        states = [initial]

        def keep(state, value, h):
            state = update(state, value, h)
            states.append(state)
            return state

        result = orig_ab3(initial, grid, velocity, keep)
        del states[1]  # the midpoint of the first interval
        last["states"] = states
        return result

    def init(self, assets):
        orig_init(self, assets)
        if refine:
            self.residual = mx.array(read_head(refine))
        lora = os.environ.get("AFT_LORA")  # read per load, so one process can load both models
        if lora:
            # Before the first call: mx.compile captures the weights when it traces.
            for key, delta in lora_deltas(lora).items():
                _, _, _, index, *path = key.split(".")  # model.transformer.layers.I.<module path>.weight
                module = self.backbone.layers[int(index)]
                for name in path[:-1]:
                    module = getattr(module, name)
                module.weight = (module.weight.astype(mx.float32) + mx.array(delta)).astype(module.weight.dtype)
            mx.eval([layer.parameters() for layer in self.backbone.layers])

    def save(self, ids, condition, reference, redo, seed):
        out = Path(record)
        out.mkdir(parents=True, exist_ok=True)
        key = condition_key(condition)
        if not (out / f"enc-{key}.npz").exists():
            (prompt, lyric), _ = self.conditions(condition)
            np.savez(out / f"enc-{key}.npz", prompt=np.array(prompt.astype(mx.float32)).astype(np.float16),
                     lyric=np.array(lyric.astype(mx.float32)).astype(np.float16),
                     condition=json.dumps(condition, ensure_ascii=False))
        states = last.pop("states")
        assert len(states) == TEACHER_STEPS + 1, len(states)
        nodes = np.stack([np.array(states[i][: len(ids)].astype(mx.float32)) for i in range(0, TEACHER_STEPS + 1, TEACHER_STEPS // STUDENT_STEPS)])
        name = f"win-{key}-{hashlib.sha1(np.asarray(ids).tobytes()).hexdigest()[:8]}-{seed}.npz"
        np.savez(out / name, ids=np.asarray(ids, np.int32), reference=np.asarray(reference, np.float32).reshape(-1, 128),
                 redo=redo, seed=seed, cond=key, states=nodes)

    def generate(self, ids, condition, reference, *, seed, redo, steps, scale, sampler=default_sampler, noise=None, full_context=False):
        steps = int(os.environ.get("AFT_STEPS", steps))
        sampler = os.environ.get("AFT_SAMPLER", sampler)
        call = dict(redo=redo, steps=steps, scale=scale, sampler=sampler, full_context=full_context)
        if refine:
            if record or (steps, sampler, scale) != (4, "euler", 1.0) or full_context:
                raise ValueError("AFT_REFINE needs streaming f4, four Euler steps, scale 1 and no recording")
            latent, info, x = features(self, orig_generate, ids, condition, reference, seed=seed, noise=noise, **call)
            latent = mx.concatenate((latent[:len(reference)], correct(x, self.residual)))
            mx.eval(latent)
            result = latent, info
        else:
            result = orig_generate(self, ids, condition, reference, seed=seed, noise=noise, **call)
        if times:
            with open(times, "a") as f:
                f.write(json.dumps({k: result[1][k] for k in ("frames", "seconds", "nfe", "sampler")}) + "\n")
        if record:
            save(self, ids, condition, reference, redo, seed)
            for n in range(1, extra + 1):
                orig_generate(self, ids, condition, reference, seed=seed + 7919 * n, noise=None, **call)
                save(self, ids, condition, reference, redo, seed + 7919 * n)
        return result

    D.ab3 = ab3
    D.AceMusicFlashDiT.__init__ = init
    D.AceMusicFlashDiT.generate = generate
