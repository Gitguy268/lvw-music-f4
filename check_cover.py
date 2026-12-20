"""Generate an original 120 BPM test phrase and measure pitch and beat retention after a cover."""

import json

import numpy as np
import soundfile as sf

from cover import ROOT, cover

NOTES = np.array([64, 69, 72, 71, 67, 64, 62, 67, 65, 69, 67, 62, 64, 65, 62, 60,
                  72, 67, 71, 74, 69, 65, 64, 62, 65, 67, 72, 69, 67, 62, 64, 60])
RATE = 48000


def phrase():
    t = np.arange(RATE // 2) / RATE
    pitch = 440 * 2 ** ((NOTES - 69) / 12)
    phase = 2 * np.pi * pitch[:, None] * t
    pluck = (np.sin(phase) + 0.28 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)) * np.exp(-5*t)
    beat = 0.45 * np.sin(2 * np.pi * 86 * t) * np.exp(-32*t)
    envelope = np.minimum(1, t * 250) * np.minimum(1, (0.5 - t) * 50)
    return (0.45 * (pluck + beat) * envelope).ravel()


def measure(x):
    notes = x.reshape(len(NOTES), -1)[:, 2400:16800]
    spec = np.abs(np.fft.rfft(notes * np.hanning(notes.shape[1]), n=RATE))
    peaks = spec[:, 230:640].argmax(axis=1) + 230
    midi = np.rint(69 + 12 * np.log2(peaks / 440))
    energy = np.sqrt(np.mean(x.reshape(-1, 480) ** 2, axis=1))
    attacks = np.maximum(0, np.diff(energy))
    lag = max(range(40, 68), key=lambda i: np.dot(attacks[:-i], attacks[i:]))
    return dict(notes=int(np.sum(midi == NOTES)), bpm=6000 / lag)


def main():
    directory = ROOT / "runs/cover-test"
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "phrase.wav"
    sf.write(source, phrase(), RATE)
    path = cover(source, "Instrumental marimba and soft upright bass, steady 120 BPM", 41, directory)
    result, rate = sf.read(path)
    assert rate == RATE and result.shape == (RATE * 16, 2)
    data = dict(source=measure(phrase()), cover=measure(result.mean(1)))
    data["passed"] = data["cover"]["notes"] >= 26 and abs(data["cover"]["bpm"] - 120) <= 3
    print(path, data, flush=True)
    (ROOT / "results/cover.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
