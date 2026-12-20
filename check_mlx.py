"""Model-free checks for the local MLX workflow. Run after installing the Flash MLX dependencies."""

import json
import sys
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import soundfile as sf
from acemusic.backend.mlx import audio_decoder

from check_cover import NOTES, RATE, measure, phrase
from compare import summary
from cover import recording
from hook import overlap
from render import MODES, main, render, saved


class Decoder:
    samples_per_latent = 2
    chunk = 128
    overlap = 32

    def decode(self, latent, *, start_sample=0):
        self.started = start_sample
        return mx.repeat(latent, repeats=2, axis=0)[start_sample:]


with patch.object(audio_decoder, "AceMusicFlashAudioDecoder", Decoder):
    overlap.install()
    d = Decoder()
    x = mx.arange(768 * 2).reshape(768, 2)
    y = x + 1024
    d.decode(x, start_sample=224)
    z = d.decode(y)
    assert d.started == 416 and mx.array_equal(z, mx.repeat(y, repeats=2, axis=0)).item()
    d.decode(y)
    assert d.started == 0
    d.decode(x)
    y[232] = 0
    d.decode(y)
    assert d.started == 0


with patch.object(sys, "argv", ["render.py", "--fast", "--caption", "piano", "--quality", "final"]):
    with redirect_stderr(StringIO()) as errors, np.testing.assert_raises(SystemExit):
        main()
    assert "--fast requires" in errors.getvalue()


class Replay:
    def run(self, song):
        assert song.state == state
        assert song.options["seed"] == 19
        assert (song.options["sampler"], song.options["steps"]) == ("ab3", 7)
        song.timeline.committed = 1
        song.status = "complete"


with TemporaryDirectory() as tmp:
    path = Path(tmp)
    state = dict(music_tokens=[1, 2], lm_complete=True, abc="K:C", condition={"caption": "piano"})
    meta = dict(status="complete", options=dict(seed=19, caption="piano"), state=state)
    np.savez(path / "state.npz", metadata=json.dumps(meta))
    render(Replay(), path, saved(path), *MODES["final"])
    state["music_tokens"] = [32768]
    np.savez(path / "state.npz", metadata=json.dumps(meta))
    with np.testing.assert_raises(ValueError):
        saved(path)
    wav = path / "test.wav"
    sf.write(wav, np.zeros(22050), 22050)
    with np.testing.assert_raises(ValueError):
        recording(wav)
    sf.write(wav, phrase(), RATE)
    assert recording(wav).shape == (16 * RATE, 2)
    assert measure(phrase()) == dict(bpm=120, notes=len(NOTES))

rows = [dict(preview=dict(full=2, joins=[2, 2, 2], first=1), joins=dict(full=2, joins=[1, 1, 1], first=1))]
assert summary(rows, "joins")["numeric_pass"]
rows[0]["joins"]["first"] = 1.02
assert not summary(rows, "joins")["numeric_pass"]
rows[0]["kaggle"] = dict(full=1, joins=[1.91] * 3, first=1)
assert not summary(rows, "kaggle")["numeric_pass"]
rows[0]["kaggle"]["joins"] = [1.89] * 3
assert summary(rows, "kaggle")["numeric_pass"]
print("MLX workflow checks passed")
