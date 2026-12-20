"""Reproduce the 90-second Flash continuation and final-render comparisons, one DiT at a time."""

import argparse
import json

import numpy as np
from acemusic.audio_output import committed_pcm
from acemusic.timeline import HOP, SAMPLES_PER_FRAME, WINDOW_FRAMES

from gate import lsd
from make_data import EXAMPLES, HELDOUT, TRAIN
from render import CREDIT, MODES, ROOT, render, saved, workers

OUT = ROOT / "runs/comparison"
PROMPTS = (161, 85, 13, 57, 41, 65, 77, 1, 29, 53, 99, 111, 125, 133, 173, 187)
RESERVE = (9, 91, 145, 153, 167, 179, 193, 199)
assert len(set(PROMPTS + RESERVE)) == 24 and not set(PROMPTS + RESERVE).intersection(TRAIN + HELDOUT)
MODES = {**MODES, "teacher": ("ab3", 16), "joins": ("euler", 4), "kaggle": ("euler", 4)}
ADAPTERS = {"joins": ROOT / "ckpt/joins/adapter-00064.safetensors",
            "kaggle": ROOT / "ckpt/kaggle/adapter-00192.safetensors"}


def checkpoint(key, mode):
    path = OUT / key / mode
    if (path / "complete").is_file():
        return path / (path / "complete").read_text()
    return None


def run(cases, mode):
    todo = [(key, index, seed) for key, index, seed in cases if not checkpoint(key, mode)]
    if not todo:
        return
    preview = mode == "preview"
    with workers(OUT / mode, merged=preview, adapter=ADAPTERS.get(mode),
                 compose=preview, resident=True) as pipe:
        for key, index, seed in todo:
            example = EXAMPLES[index]
            if preview:
                source = {"options": dict(caption=example["caption"], lyrics=example.get("lyrics") or "",
                                          duration=90, seed=seed, abc=False)}
            else:
                source = saved(checkpoint(key, "preview"))
            root = OUT / key / mode
            root.mkdir(parents=True, exist_ok=True)
            song = render(pipe, root, source, *MODES[mode])
            frames = len(song.state["music_tokens"])
            if not 2200 <= frames <= 2250 or song.timeline.committed != frames * SAMPLES_PER_FRAME:
                raise ValueError(f"{key}: incomplete 90 s render ({frames} frames)")
            (root / "pending").write_text(song.id)
            (root / "pending").replace(root / "complete")
            print(key, mode, frames, flush=True)


def score(key, modes):
    base = saved(checkpoint(key, "preview"))
    target = committed_pcm(checkpoint(key, "teacher") / "audio.f32")
    row = dict(case=key, frames=len(base["state"]["music_tokens"]))
    start = WINDOW_FRAMES * SAMPLES_PER_FRAME
    boundaries = list(range(start, len(target), HOP * SAMPLES_PER_FRAME))
    for mode in ["teacher", *modes]:
        path = checkpoint(key, mode)
        meta = saved(path)
        assert meta["options"]["seed"] == base["options"]["seed"]
        assert meta["state"] == base["state"]
        if mode == "teacher":
            continue
        pcm = committed_pcm(path / "audio.f32")
        assert pcm.shape == target.shape
        def distance(i, end):
            return lsd(pcm[i:end], target[i:end])
        row[mode] = dict(first=distance(0, start),
                         joins=[distance(i, i + 50 * SAMPLES_PER_FRAME) for i in boundaries],
                         full=distance(0, len(target)))
    return row


def summary(rows, mode):
    def means(name):
        return {key: float(np.mean([r[name][key] for r in rows])) for key in ("first", "joins", "full")}
    base, new = means("preview"), means(mode)
    if mode in ADAPTERS:
        passed = new["first"] <= 1.01 * base["first"] and new["joins"] <= .95 * base["joins"]
    else:
        passed = new["full"] <= .9 * base["full"]
    return dict(preview=base, candidate=new, numeric_pass=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    parser.add_argument("group", choices=["pilot", "main", "reserve", "quality", "ab3", "kaggle", "kaggle-reserve"])
    args = parser.parse_args()
    cases = [(f"{i:03d}-{s}", i, s) for i in PROMPTS for s in (41, 73)]
    if args.group in ("reserve", "kaggle-reserve"):
        cases = [(f"{i:03d}-97", i, 97) for i in RESERVE]
    if args.group in ("pilot", "quality"):
        cases = cases[:4:2]
    modes = ["final", "midpoint"] if args.group == "quality" else ["joins"]
    if args.group.startswith("kaggle"):
        modes = ["kaggle"]
    if args.group == "ab3":
        cases = cases[::2]  # One fixed seed for every main prompt.
        modes = ["final"]
    for mode in ["preview", *modes, "teacher"]:
        run(cases, mode)
    rows = [score(k, ["preview", *modes]) for k, _, _ in cases]
    report = {mode: summary(rows, mode) for mode in modes}
    print(report, flush=True)
    (ROOT / f"results/{args.group}.json").write_text(json.dumps({**report, "rows": rows}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
