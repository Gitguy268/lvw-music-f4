<div align="center">

# LvW-Music-f4

A four-step diffusion transformer for ACE Music v1 Flash, trained on a MacBook Air M4. It renders a 30.72 second window in four Euler passes.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4) · [Results](#results) · [Use it](#use-it) · [Train it yourself](#train-it-yourself)

![License](https://img.shields.io/badge/code-Apache--2.0-blue) ![Weights](https://img.shields.io/badge/weights-ACE%20Music%20v1%20Flash%20Community%20License-orange) ![Gate](https://img.shields.io/badge/original%20f4%20gate-passed-brightgreen) ![DiT](https://img.shields.io/badge/DiT%20passes-4%20Euler-informational)

</div>

Based on [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) by [ACE Music](https://acemusic.ai). Flash writes music tokens, then a diffusion transformer (DiT) turns them into audio latents. I trained a rank 32 LoRA to follow a 17-pass AB3 teacher in four Euler steps. The language model and audio decoder are unchanged.

Not affiliated with or endorsed by ACE Music or TimeDomain, Inc.

## Flash 0.3.2 update

[Listen to a 12 second jazz trio sample](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/blob/main/samples/jazz-trio-refined.flac) · [Scores by window](results/refine.json)

The optional `refine.safetensors` correction uses the four predictions f4 already makes. It leaves the original LoRA, merged DiT and overlap frames unchanged. I trained 640 coefficients on a MacBook Air M4 by fitting a ridge regression for each of the 128 latent channels. Each channel uses its final value and four predicted velocities to estimate the residual to the AB3 teacher.

Training used 10,240 new frames from 16 windows across eight training songs. I kept the original eight test songs separate, replayed f4 with the same noise, music tokens and teacher overlap, then decoded all new frames. Lower scores mean a closer match to the 17-pass AB3 teacher.

| Windows | f4 latent error | Refined latent error | f4 spectral distance | Refined spectral distance |
| --- | ---: | ---: | ---: | ---: |
| All 24 | 0.1343 | 0.1302 | 3.126 dB | 3.065 dB |
| 16 continuations including tails | 0.1408 | 0.1365 | 3.317 dB | 3.247 dB |

The correction passed the check requiring both means to fall overall and on continuations. Latent error fell on 19 of 24 windows and spectral distance fell on 21 of 24. Each window counts equally, including short endings. These are matched window tests. They do not measure listener preference or drift across an entire song.

## Results

The following full-window scores and timings are from the original December 14 run with Flash 0.1.2. They compare against AB3. Flash 0.3.2 defaults to midpoint and the original timings do not measure that default.

24 held-out windows from 8 songs whose prompts were not in training (first windows, continuation windows and short tails). Every config renders the same tokens, lyrics and noise. Distances are to the 17-pass teacher (AB3 with 16 intervals). Spectral distance is a multi-resolution log-spectral distance of the decoded audio, in dB. Times are the MLX DiT on a MacBook Air M4 (16 GB), one 768-frame window.

| DiT | Passes | Latent error | Spectral distance | Seconds per window |
| --- | ---: | ---: | ---: | ---: |
| Upstream AB3, 16 intervals (teacher) | 17 | 0 | 0 | 28.6 |
| Upstream AB3, 7 intervals | 8 | 0.079 | 2.48 dB | 14.5 |
| Upstream Euler, 4 steps | 4 | 0.220 | 4.49 dB | 7.1 |
| LvW-Music-f4, 4 steps | 4 | 0.134 | 3.13 dB | 7.2 |

The gate was set before training: the student must be at least 20% closer to the teacher than plain 4-step Euler in spectral distance, and closer in latent error. It is 30% closer, so it passed. It is not as close as 8 passes of the original. Continuation windows, which carry on from the audio before them, are worse than first windows (3.32 dB against 2.75 dB).

A whole 52 s song through the streaming pipeline (held-out prompt 006, same seed, so the same music tokens): 3.47 dB from the teacher's song, where two unrelated songs are 12.6 dB apart. The song took 1 min 42 s instead of about 3 min. Both versions are on the [model page](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/tree/main/samples).

<details>
<summary>PyTorch on Metal: torch.compile and float16</summary>

`bench.py`, PyTorch 2.15 on MPS, one held-out 768-frame window, median of 2 runs after a warm-up.

| DiT | Variant | Passes | Seconds | Latent change vs bfloat16 |
| --- | --- | ---: | ---: | ---: |
| Upstream AB3 | eager bfloat16 | 16 | 31.7 | |
| Upstream AB3 | eager float16 | 16 | 32.2 | 1.2% |
| LvW-Music-f4 | eager bfloat16 | 4 | 8.0 | |
| LvW-Music-f4 | eager float16 | 4 | 7.9 | 0.7% |

`torch.compile` does not run on MPS here: TorchInductor writes a Metal kernel that fails to compile (`InductorError: SyntaxError`), for both models. float16 is no faster than bfloat16 on this GPU. On Apple silicon the speed comes from fewer passes.

On NVIDIA, upstream already compiles the DiT with TorchInductor when `ACEMUSIC_COMPILE=1` (`acemusic/backend/pytorch/compiled.py`), and the fewer passes apply there too. I have no NVIDIA GPU, so neither that nor TensorRT or FP8 is tested.

</details>

<details>
<summary>Training</summary>

- Teacher data: 70 songs of 52 s from the built-in examples (none of the 8 held-out prompts), written by the 4-bit MLX language model and rendered by the upstream streaming pipeline. Each window was rendered twice with different noise: 418 windows. `hook/aft.py` saves the teacher's state at every 4th node of its 16-interval grid; those nodes are exactly the 4-step Euler grid.
- Target: at each of the 4 nodes the student sees the teacher's state and learns the teacher's mean velocity to the next node. Overlap rows of continuation windows are set the way upstream sets them and left out of the loss.
- Model: LoRA rank 32 on every linear layer of the 24-layer backbone (31M parameters), except the GDN input projection of layers 18 to 23, which the refiner reads directly. Text encoders, embeddings and heads are unchanged.
- 1000 steps, batch 1, AdamW, learning rate 1e-4 with warm-up and cosine decay, bfloat16 autocast with gradient checkpointing, PyTorch on MPS: 6.8 GB, about 8.5 s per step, 2.5 hours. Teacher data took 5.5 hours.

</details>

## Use it

Tested with [Flash 0.3.2 at `7b52555`](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/7b525551f3419b2e106d848f5ed413a2f0b0c84a) and [weights `24af681`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04). Use the MLX worker on Apple silicon. The Flash LoRA picker targets the language model. This adapter targets the DiT.

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash upstream
git -C upstream checkout 7b525551f3419b2e106d848f5ed413a2f0b0c84a
uv venv -p 3.13 .venv
source .venv/bin/activate
uv pip install -e "upstream[mlx]"
hf download ACE-Music/ACE-Music-V1-Flash --revision 24af681c6be59f85cca8213a898de2e0b854ea04 --local-dir models \
  --include "config.json" "LICENSE" "decoder/*" "dit/*" "lm-mlx-4bit/*"
hf download Lucasgitguy-co/LvW-Music-f4 --local-dir release \
  --include "adapter.safetensors" "refine.safetensors" "LICENSE" "NOTICE"
PYTHONPATH="$PWD/hook" AFT_STEPS=4 AFT_SAMPLER=euler AFT_LORA="$PWD/release/adapter.safetensors" \
  AFT_REFINE="$PWD/release/refine.safetensors" \
  python -m acemusic.generate --models "$PWD/models" --target "$PWD/models/lm-mlx-4bit" \
  --drafter "$PWD/models/no-drafter" --caption "Instrumental jazz trio, brushed drums, warm double bass, soft piano" \
  --duration 12 --seed 41 --out runs
```

Omit `AFT_REFINE` to run the original f4. The correction requires streaming windows, four Euler steps and guidance scale 1. The hook works only with MLX. If using the merged `dit/` from Hugging Face, pass `--dit /path/to/dit` and remove `AFT_LORA` to avoid applying the adapter twice. With PyTorch use the merged weights and explicitly select four Euler steps in the sampler.

## Train it yourself

Start with the setup above. The original training run recorded the teacher with Flash `f2a5da7`. The updated recorder requests 16 AB3 intervals explicitly so the saved states line up with the four Euler steps. New generations can differ by runtime version.

```sh
uv pip install -e "upstream[mlx,pytorch]" peft
.venv/bin/python make_data.py heldout   # 8 songs, about 25 min
.venv/bin/python make_data.py train     # 70 songs, about 5 h
.venv/bin/python train.py --steps 1000  # about 2.5 h
.venv/bin/python gate.py ckpt/adapter-01000.safetensors
.venv/bin/python bench.py ckpt/adapter-01000.safetensors
.venv/bin/python merge.py ckpt/adapter-01000.safetensors merged
.venv/bin/python refine.py
```

To fit just the correction, use the downloaded `release/adapter.safetensors` as `ckpt/adapter-01000.safetensors` with the training and held-out data. Only data generation and LoRA training support resume. `python3 selftest.py` checks the adapter format and the grid without models.

| File | What it does |
| --- | --- |
| `hook/aft.py` | Patches the upstream MLX DiT worker: records teacher windows, sets steps and solver, adds an adapter at load |
| `make_data.py` | Runs the upstream pipeline on the built-in examples with the hook recording |
| `train.py` | Trains the LoRA in PyTorch on MPS |
| `refine.py` | Fits the correction and scores it against the original f4 |
| `gate.py` | Scores student and baselines against the teacher on held-out windows (MLX) |
| `bench.py` | Times PyTorch eager, `torch.compile` and float16 |
| `merge.py` | Writes the drop-in `dit/` folder |

## Licence

The code here is Apache-2.0 ([LICENSE](LICENSE)). The adapter, correction and merged DiT were trained on outputs of ACE Music v1 Flash, so they are Model Derivatives under the [ACE Music v1 Flash Community License Agreement](LICENSE-MODEL), with its use policy, attribution and commercial terms. See [NOTICE](NOTICE).

ACE Music: https://acemusic.ai
