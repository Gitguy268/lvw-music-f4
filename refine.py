"""Fit and evaluate a channel-wise residual head for LvW-Music-f4 on Apple silicon.
Based on ACE Music v1 Flash by ACE Music (https://acemusic.ai).
"""

import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ckpt/refine"
TRAIN = ROOT / "data/train"
TEST = ROOT / "data/heldout"


def training_set():
    # One first and one continuation per song, ignoring the alternate seed and short tails.
    for seed in (128, 70, 106, 46, 140, 12, 150, 36):
        for path in sorted(TRAIN.glob(f"win-*-{seed}.npz")):
            with np.load(path) as w:
                if len(w["ids"]) == 768:
                    yield path


def render(dit, path):
    import mlx.core as mx
    from gate import aft

    with np.load(path) as w, np.load(path.parent / f"enc-{w['cond']}.npz") as enc:
        states = w["states"]
        new = len(w["reference"])
        _, _, x = aft.features(
            dit, type(dit).generate, w["ids"].tolist(), json.loads(str(enc["condition"])),
            mx.array(w["reference"]), seed=int(w["seed"]), redo=int(w["redo"]), steps=4,
            scale=1.0, sampler="euler", noise=mx.array(states[0]),
        )
        print(path.stem, flush=True)
        return np.array(x), states[-1, new:]


def fit(x, target):
    # Independent ridge regressions keep parameter count low and shrink toward unmodified f4.
    features = x.transpose(1, 0, 2).astype(np.float64)
    xt = features.transpose(0, 2, 1)
    error = (target - x[:, :, 0]).T
    gram = xt @ features + 0.001 * len(x) * np.eye(x.shape[-1])
    return np.linalg.solve(gram, xt @ error[..., None])[..., 0].astype(np.float32)


def evaluate():
    import mlx.core as mx
    from gate import AceMusicFlashAudioDecoder, aft, lsd

    weights = aft.read_head(OUT / "refine.safetensors")
    decoder = AceMusicFlashAudioDecoder(ROOT / "models/decoder")

    def audio(latent):
        return np.array(decoder.decode(mx.array(latent)))

    rows = []
    for path in sorted(TEST.glob("win-*.npz")):
        with np.load(OUT / path.name) as w:
            x, y = w["x"], w["y"]
        row = dict(window=path.stem, new_frames=len(x))
        teacher = audio(y)
        for label, latent in (("f4", x[..., 0]), ("refined", aft.correct(x, weights))):
            row[label] = dict(latent=float(np.linalg.norm(latent - y) / np.linalg.norm(y)),
                              lsd=lsd(audio(latent), teacher))
        rows.append(row)
        print(row, flush=True)

    def mean(label, metric, group):
        return float(np.mean([r[label][metric] for r in group]))

    assert len(rows) == 24
    results = {}
    for key, group in (("all", rows), ("continuation", [r for r in rows if r["new_frames"] < 768])):
        results[key] = {label: {metric: mean(label, metric, group) for metric in ("latent", "lsd")}
                        for label in ("f4", "refined")}
    results["pass"] = all(group["refined"][m] < group["f4"][m] for group in results.values()
                          for m in ("latent", "lsd"))
    print(results, flush=True)
    results["rows"] = rows
    (ROOT / "results/refine.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def main():
    import mlx.core as mx
    from gate import AceMusicFlashDiT

    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["AFT_LORA"] = str(ROOT / "ckpt/adapter-01000.safetensors")
    os.environ["ACEMUSIC_MLX_ON_DEMAND_ENCODERS"] = "0"
    paths = list(training_set())
    keys = {p.stem.split("-")[1] for p in paths}
    assert len(paths) == 16 and len(keys) == 8
    assert keys.isdisjoint(p.stem.split("-")[1] for p in TEST.glob("win-*.npz"))
    dit = AceMusicFlashDiT(ROOT / "models/dit")
    inputs, targets = zip(*(render(dit, p) for p in paths))
    x = np.concatenate(inputs)
    weights = fit(x, np.concatenate(targets))
    assert np.isfinite(weights).all()
    save_file({"residual": weights}, OUT / "refine.safetensors",
              metadata={"model": "LvW-Music-f4", "change": "New residual head based on ACE Music v1 Flash"})
    print("trained", weights.shape, len(x), flush=True)
    for path in sorted(TEST.glob("win-*.npz")):
        x, y = render(dit, path)
        np.savez(OUT / path.name, x=x, y=y)
    del dit
    mx.clear_cache()
    evaluate()


if __name__ == "__main__":
    main()
