"""Measure the MLX worker on five matched 52 second songs and a three minute stream."""

import json
from statistics import median
from time import perf_counter

import numpy as np
from acemusic.audio_output import committed_pcm

from render import ROOT, render, saved, workers

OUT = ROOT / "runs/speed"


def metrics(song):
    pcm = committed_pcm(song.pcm)
    if not np.isfinite(pcm).all() or len(pcm) != 1920 * len(song.state["music_tokens"]):
        raise ValueError("Invalid PCM or missing samples")
    packets = [e for e in song.events if e["event"] == "audio"]
    cursor = 0
    late = 0.0
    for p in packets:
        if p["start"] != cursor:
            raise ValueError("Gap in published audio")
        late = max(late, p["elapsed"] - packets[0]["elapsed"] - cursor / 48000)
        cursor = p["end"]
    assert cursor == len(pcm)
    return dict(seconds=song.events[-1]["elapsed"], first=packets[0]["elapsed"],
                peak_mib=max(e["mlx_memory_mib"]["peak"] for e in song.events if "mlx_memory_mib" in e),
                audio_seconds=cursor / 48000, playback_buffer_needed=late)


def benchmark(fast, references):
    name = "merged_resident" if fast else "adapter_on_demand"
    root = OUT / name
    start = perf_counter()
    adapter = None if fast else ROOT / "release/adapter.safetensors"
    with workers(root, merged=fast, adapter=adapter, resident=fast, reuse=fast) as pipe:
        load = perf_counter() - start
        print(name, "cold load", load, flush=True)
        rows = []
        # Warm up on another song so neither worker gets a condition cache hit.
        for i in (131, 6, 31, 56, 81, 106):
            path = next((ROOT / f"data/heldout/runs/{i:03d}").glob("*/state.npz"))
            song = render(pipe, root, saved(path.parent), "euler", 4)
            if i == 131:
                continue
            row = metrics(song)
            assert row["audio_seconds"] == 52
            if fast:
                ref = committed_pcm(references[i])
                diff = np.linalg.norm(ref - committed_pcm(song.pcm))
                row["snr_db"] = float(20 * np.log10(np.linalg.norm(ref) / diff)) if diff else "identical"
            else:
                references[i] = song.pcm
            print(name, i, row, flush=True)
            rows.append(row)
    result = dict(load_seconds=load, median_seconds=median(r["seconds"] for r in rows),
                  median_first=median(r["first"] for r in rows), peak_mib=max(r["peak_mib"] for r in rows),
                  runs=rows)
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    references = {}
    base = benchmark(False, references)
    fast = benchmark(True, references)
    with workers(OUT / "stress", merged=True, resident=True, reuse=True, compose=True) as pipe:
        song = render(pipe, OUT / "stress", {"options": dict(
            caption="Instrumental neo soul trio, electric piano, bass and quiet drums", seed=301,
            duration=180, abc=False)}, "euler", 4)
        stress = metrics(song)
    passed = (fast["median_seconds"] <= 0.9 * base["median_seconds"]
              and fast["median_first"] <= 1.05 * base["median_first"]
              and max(fast["peak_mib"], stress["peak_mib"]) < 12288
              and stress["audio_seconds"] >= 179 and stress["playback_buffer_needed"] == 0
              and all(r["snr_db"] == "identical" or r["snr_db"] > 60 for r in fast["runs"]))
    report = dict(adapter=base, merged=fast, stress=stress, passed=passed)
    (ROOT / "results/speed.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("stress", stress, "passed", passed)


if __name__ == "__main__":
    main()
