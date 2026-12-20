"""Rearrange a local instrumental recording using ACE-Step 1.5 Turbo on Apple silicon."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from acemusic.audio_output import committed_pcm, write_wav
from acemusic.backend import step15
from acemusic.backend.step15.cover import cover_codes
from acemusic.backend.step15.pipeline import StepStream, normalize
from acemusic.session import Session

ROOT = Path(__file__).resolve().parent


def recording(path):
    if not path.is_file():
        raise ValueError("Choose a local audio file")
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        if not (8000 <= rate <= 192000 and f.channels in (1, 2) and 0 < len(f) <= 600 * rate):
            raise ValueError("Expected up to ten minutes of mono or stereo audio at 8 to 192 kHz")
        x = f.read(dtype="float32", always_2d=True)
    if not np.isfinite(x).all() or not np.any(x):
        raise ValueError("Silent or non-finite audio")
    if rate != 48000:
        x = resample_poly(x, 48000, rate, axis=0)
    return np.broadcast_to(x, (len(x), 2))


def cover(path, caption, seed, out):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.pop("ACEMUSIC_ENGINE_LORA", None)
    import mlx.core as mx
    from acemusic.backend.step15.mlx import Audio

    pcm = recording(path)
    out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(1024**3)
    with TemporaryDirectory(dir=out) as tmp, TemporaryDirectory() as links:
        # ExFAT stores ._ sidecars that upstream otherwise opens as safetensors.
        for folder in ("Qwen3-Embedding-0.6B", "vae", "acestep-v15-turbo"):
            target = Path(links) / folder
            target.mkdir()
            for item in (ROOT / "models/step15" / folder).iterdir():
                if item.is_file() and not item.name.startswith("."):
                    (target / item.name).symlink_to(item)
        key = uuid4().hex
        ref = Path(tmp) / key
        ref.mkdir()
        pcm.astype("<f4", copy=False).tofile(ref / "audio.f32")
        seconds = max(10, (len(pcm) + 47999) // 48000)
        del pcm
        values = dict(reference_id=key, caption=caption, seed=seed, duration=seconds, streaming=True)
        options = normalize(values, None, "turbo", Path(tmp))["options"]
        song = Session(Path(tmp), options)
        audio = Audio(Path(links), "turbo", staged=True)
        codes = cover_codes(song, audio, "mlx")
        song.state = dict(format=step15.FORMAT, metadata=dict(caption=caption, duration=seconds,
                          language="unknown"), lyrics="[Instrumental]", codes=codes)
        step15.validate(song.state)
        StepStream(song, audio, audio.params).finish(codes)
        result = committed_pcm(song.pcm)
        step15.check_pcm(result, seconds)
        destination = out / f"cover-{song.id}.wav"
        write_wav(result, destination)
        print(f"{seconds} s, peak MLX allocation {mx.get_peak_memory() / 2**30:.2f} GiB")
        return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--caption", required=True, help="describe the new arrangement")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/covers")
    args = parser.parse_args()
    print(cover(args.recording, args.caption, args.seed, args.out))
