"""Pack only numeric training inputs, the starting adapter and its notices for a private Kaggle dataset."""

import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from make_data import ROOT, TRAIN

OUT = ROOT / "logs/kaggle/input"
INITIAL = ROOT / "ckpt/joins/adapter-00064.safetensors"


def job_files(owner):
    dataset = dict(title="LvW f4 training windows", id=f"{owner}/lvw-f4-training-windows",
                   licenses=[{"name": "other"}],
                   description="Private training inputs based on ACE Music v1 Flash (https://acemusic.ai). See LICENSE-MODEL and NOTICE.")
    job = dict(title="LvW f4 continuation training", id=f"{owner}/lvw-f4-continuation-training",
               code_file="run.py", language="python", kernel_type="script",
               is_private=True, enable_gpu=True, enable_internet=True, enable_tpu=False,
               dataset_sources=[dataset["id"]])
    with INITIAL.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    runner = (ROOT / "kaggle_job.py.in").read_text().replace("START_SHA256", digest)
    runner = runner.replace("AFT_SOURCE", repr((ROOT / "hook/aft.py").read_text()))
    runner = runner.replace("TRAIN_SOURCE", repr((ROOT / "train.py").read_text()))
    compile(runner, "run.py", "exec")
    job_dir = OUT.parent / "job"
    job_dir.mkdir(exist_ok=True)
    (job_dir / "run.py").write_text(runner)
    (job_dir / "kernel-metadata.json").write_text(json.dumps(job, indent=2))
    (OUT / "dataset-metadata.json").write_text(json.dumps(dataset, indent=2))


def main():
    # Use the owner from the Kaggle CLI. Refuse to stage unrelated files for upload.
    meta = OUT / "dataset-metadata.json"
    if not meta.is_file():
        raise SystemExit("Run kaggle datasets init -p logs/kaggle/input first")
    owner = json.loads(meta.read_text())["id"].split("/")[0]
    if any(p.name not in (meta.name, "f4.zip") and not p.name.startswith("._") for p in OUT.iterdir()):
        raise ValueError("Unexpected files in the Kaggle input folder")
    original = sorted((ROOT / "data/continuations").glob("win-*.npz"))
    assert len(original) == 16
    windows = list(original)
    for seed in TRAIN:
        if seed in TRAIN[::4][:16]:
            continue
        for path in sorted((ROOT / "data/train").glob(f"win-*-{seed}.npz")):
            with np.load(path) as w:
                if len(w["ids"]) == 768 and len(w["reference"]) == 256:
                    windows.append(path)
                    break
        if len(windows) == 48:
            break
    assert len(windows) == len({p.stem.split("-")[1] for p in windows}) == 48
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        with zipfile.ZipFile(Path(tmp) / "f4.zip", "w") as archive:
            for path in windows:
                with np.load(path) as w:
                    enc = f"enc-{w['cond']}.npz"
                    np.savez(Path(tmp) / path.name, **{k: w[k] for k in ("states", "ids", "reference", "redo", "cond")})
                with np.load(path.parent / enc) as e:
                    np.savez(Path(tmp) / enc, prompt=e["prompt"], lyric=e["lyric"])
                for name in (path.name, enc):
                    archive.write(Path(tmp) / name, "data/" + name)
            archive.write(INITIAL, "initial.safetensors")
            for name in ("NOTICE", "LICENSE-MODEL", "LICENSE"):
                archive.write(ROOT / name, name)
        (Path(tmp) / "f4.zip").replace(OUT / "f4.zip")
    job_files(owner)


if __name__ == "__main__":
    main()
