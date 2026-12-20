"""Generate an f4 preview or render a saved Flash session again on Apple silicon."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from acemusic.audio_output import committed_pcm, write_wav
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session

ROOT = Path(__file__).resolve().parent
MODES = {"preview": ("euler", 4), "final": ("ab3", 7), "midpoint": ("midpoint", 16)}
CREDIT = "Based on ACE Music v1 Flash by ACE Music (https://acemusic.ai)."


def saved(path):
    meta = Session.saved_metadata(path / "state.npz")
    state = meta.get("state") or {}
    codes = state.get("music_tokens")
    if (meta["status"] != "complete" or state.get("lm_complete") is not True
            or not isinstance(state.get("condition"), dict) or not state["condition"]
            or not isinstance(codes, list) or not 1 <= len(codes) <= 15000
            or any(type(c) is not int or not 0 <= c < 32768 for c in codes)
            or type(meta["options"].get("seed")) is not int or not 0 <= meta["options"]["seed"] < 2**32):
        raise ValueError("Expected a complete local Flash song with a seed and music tokens")
    return meta


@contextmanager
def workers(root, *, merged=False, adapter=None, compose=False, resident=False, reuse=False):
    """Use one DiT per process. A replay never starts a language model."""
    if merged and adapter:
        raise ValueError("Choose either the merged f4 or an adapter")
    clean = ["env"]
    for key in os.environ:
        if key.startswith("AFT_") or key == "ACEMUSIC_ENGINE_LORA":
            clean.extend(["-u", key])
    audio = [*clean, "MLX_CONV_WINOGRAD=0", f"ACEMUSIC_MLX_ON_DEMAND_ENCODERS={int(not resident)}"]
    if adapter or reuse:
        audio.append(f"PYTHONPATH={ROOT / 'hook'}")
    if adapter:
        audio.append(f"AFT_LORA={adapter.resolve(strict=True)}")
    if reuse:
        audio.append("AFT_REUSE_PCM=1")
    dit = ROOT / ("merged/dit" if merged else "models/dit")
    commands = {"audio": audio + [sys.executable, "-m", "acemusic.backend.mlx.worker",
                                  "--dit", str(dit), "--decoder", str(ROOT / "models/decoder")]}
    if compose:
        commands["lm"] = [*clean, sys.executable, "-m", "acemusic.backend.mlx.lm",
                          "--checkpoint", str(ROOT / "models/lm-mlx-4bit")]
    pipe = Pipeline(commands, root / "logs", quiet=True)
    try:
        for worker in dict.fromkeys(pipe.workers.values()):
            worker.wait_ready()
        yield pipe
    finally:
        pipe.close()


def render(pipe, root, source, sampler, steps):
    options = validate_options(dict(source["options"], sampler=sampler, steps=steps, cfg_scale=1,
                                    fixed_window=True, streaming=True, music=True))
    song = Session(root, options)
    song.state = source.get("state")
    pipe.run(song)
    if song.status != "complete" or not song.timeline.committed:
        error = next((e["message"] for e in reversed(song.events) if e["event"] == "error"), song.status)
        raise RuntimeError(f"{song.directory}: {error}")
    return song


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--session", type=Path, help="directory containing a complete state.npz")
    source.add_argument("--caption")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--lyrics")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quality", choices=MODES, default="preview")
    parser.add_argument("--fast", action="store_true", help="faster preview WAV export using merged/dit")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.session:
        if any(v is not None for v in (args.duration, args.lyrics, args.seed)):
            parser.error("replay uses the saved duration, lyrics and seed")
        data = saved(args.session)
    else:
        data = {"options": dict(caption=args.caption, duration=args.duration, lyrics=args.lyrics or "",
                                seed=args.seed, abc=False)}
    preview = args.quality == "preview"
    merged = preview and (ROOT / "merged/dit/weights.safetensors").is_file()
    if args.fast and not merged:
        parser.error("--fast requires --quality preview and the f4 weights under merged/dit")
    adapter = ROOT / "release/adapter.safetensors" if preview and not merged else None
    with workers(args.out, merged=merged, adapter=adapter, compose=not args.session,
                 resident=args.fast, reuse=args.fast) as pipe:
        song = render(pipe, args.out, data, *MODES[args.quality])
    write_wav(committed_pcm(song.pcm), song.directory / "music.wav")
    print(song.directory / "music.wav")


if __name__ == "__main__":
    main()
