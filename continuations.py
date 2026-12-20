"""Replace teacher context with the original f4's own preceding window for seam training."""

import json
import os
import shutil

import mlx.core as mx
import numpy as np

from gate import ROOT, AceMusicFlashDiT
from make_data import TRAIN

SOURCE = ROOT / "data/train"
OUT = ROOT / "data/continuations"


def main():
    OUT.mkdir(exist_ok=True)
    os.environ["AFT_LORA"] = str(ROOT / "release/adapter.safetensors")
    os.environ["ACEMUSIC_MLX_ON_DEMAND_ENCODERS"] = "0"
    dit = AceMusicFlashDiT(ROOT / "models/dit")
    for seed in TRAIN[::4][:16]:
        pair = {}
        for path in SOURCE.glob(f"win-*-{seed}.npz"):
            with np.load(path) as w:
                if len(w["ids"]) == 768:
                    pair[len(w["reference"])] = (path, dict(w))
        _, first = pair[0]
        path, following = pair[256]
        if (OUT / path.name).exists():
            continue
        assert first["cond"] == following["cond"]
        np.testing.assert_array_equal(first["ids"][-256:], following["ids"][:256])
        enc = SOURCE / f"enc-{first['cond']}.npz"
        with np.load(enc) as e:
            condition = json.loads(str(e["condition"]))
        audio, info = dit.generate(first["ids"].tolist(), condition, mx.array(first["reference"]),
                                   seed=seed, redo=0, steps=4, scale=1, sampler="euler",
                                   noise=mx.array(first["states"][0]))
        assert info["nfe"] == 4
        following["reference"] = np.array(audio[-256:])
        assert np.isfinite(following["reference"]).all()
        shutil.copyfile(enc, OUT / enc.name)
        np.savez(OUT / "pending.npz", **following)
        (OUT / "pending.npz").replace(OUT / path.name)
        print(path.name, flush=True)


if __name__ == "__main__":
    main()
