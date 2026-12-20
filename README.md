<div align="center">

# LvW-Music-f4

A four-step diffusion transformer for ACE Music v1 Flash, trained on a MacBook Air M4. It renders a 30.72 second window in four Euler passes.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4) · [Preview and replay](#preview-and-replay) · [Covers](#cover-a-local-instrumental-recording) · [Results](#results) · [Use it](#use-it) · [Train it yourself](#train-it-yourself)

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

Tested with [Flash 0.3.2 at `122a390`](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/122a39098aa0854cdb6e2b439d959b79a4b018d7) and [weights `24af681`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04). Use the MLX worker on Apple silicon. The Flash LoRA picker targets the language model. This adapter targets the DiT.

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash upstream
git -C upstream checkout 122a39098aa0854cdb6e2b439d959b79a4b018d7
uv venv -p 3.13 .venv
source .venv/bin/activate
uv pip install -e "upstream[mlx]"
hf download ACE-Music/ACE-Music-V1-Flash --revision 24af681c6be59f85cca8213a898de2e0b854ea04 --local-dir models \
  --include "config.json" --include "LICENSE" --include "decoder/*" --include "dit/*" --include "lm-mlx-4bit/*"
hf download Lucasgitguy-co/LvW-Music-f4 adapter.safetensors refine.safetensors LICENSE NOTICE --local-dir release
PYTHONPATH="$PWD/hook" AFT_STEPS=4 AFT_SAMPLER=euler AFT_LORA="$PWD/release/adapter.safetensors" \
  AFT_REFINE="$PWD/release/refine.safetensors" \
  python -m acemusic.generate --models "$PWD/models" --target "$PWD/models/lm-mlx-4bit" \
  --drafter "$PWD/models/no-drafter" --caption "Instrumental jazz trio, brushed drums, warm double bass, soft piano" \
  --duration 12 --seed 41 --out runs
```

Omit `AFT_REFINE` to run the original f4. The correction requires streaming windows, four Euler steps and guidance scale 1. The hook works only with MLX. If using the merged `dit/` from Hugging Face, pass `--dit /path/to/dit` and remove `AFT_LORA` to avoid applying the adapter twice. With PyTorch use the merged weights and explicitly select four Euler steps in the sampler.

### Preview and replay

[Listen to the preview](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/blob/main/samples/jazz-preview.flac) · [Listen to the final render](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/blob/main/samples/jazz-final.flac)

| Quality | Model | Evaluations per window | Mean spectral distance |
| --- | --- | ---: | ---: |
| `preview` | f4, Euler | 4 | 2.892 dB |
| `final` | Flash, AB3 | 8 | 2.597 dB |
| `midpoint` | Flash, midpoint | 32 | 1.263 dB on the two pilot songs only |

The [two-song pilot](results/quality.json) gave 2.657 dB for preview, 2.419 dB for final and 1.263 dB for midpoint. The eight-pass result fell short of the 10% target on those two songs. Across [all 16 main prompts with seed 41](results/ab3.json), final was closer to the 17-pass AB3 reference on 11 songs, with a 10.2% reduction in mean spectral distance. This measures similarity to the reference. Listener preference can differ.

```sh
python render.py --caption "Instrumental jazz trio with brushed drums" --duration 52 --seed 41
python render.py --session runs/SESSION_ID --quality final
```

Use the directory containing the first command’s `music.wav` and `state.npz` in place of `runs/SESSION_ID`. Replay keeps the saved music tokens, condition and seed, skips the language model and writes a new session. Keep session directories private if the inputs are private. The preview uses the original four pass f4 without the optional correction. The final and midpoint modes load only the original Flash DiT.

### Faster WAV export

```sh
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Lucasgitguy-co/LvW-Music-f4", revision="fe1f31f0ff564ce4b3efd333ea477475c20711f6", allow_patterns=["dit/*","LICENSE","NOTICE"], local_dir="merged")'
python render.py --session runs/SESSION_ID --quality preview --fast
```

The merged weights take another 5.9 GB. Preview uses them when present. Adding `--fast` keeps the text encoders loaded and reuses two decoder chunks when the 240 locked frames match. The normal decoder handles a mismatch.

| Five 52 second songs on a 16 GB M4 | Adapter on demand | Merged with `--fast` |
| --- | ---: | ---: |
| Worker startup, single observation | 28.5 s | 14.7 s |
| Median first packet after warm-up | 12.2 s | 9.8 s |
| Median full render after warm-up | 66.4 s | 53.5 s |
| Peak audio worker MLX allocation | 8,426 MiB | 5,965 MiB |

Waveform SNR ranged from 72.9 to 82.6 dB. The [immediate playback test](results/speed.json) failed. A 179.8 second song took 221.4 seconds including composition. The packets were contiguous but playing from the first packet would have required another 44 seconds of buffering. macOS reported intermittent memory pressure during composition. MLX figures cover the audio worker alone. Play the finished WAV.

### Cover a local instrumental recording

[Original 16 second phrase](https://github.com/Gitguy268/lvw-music-f4/releases/download/v1.2.0/source.flac) · [Marimba cover](https://github.com/Gitguy268/lvw-music-f4/releases/download/v1.2.0/marimba.flac) · [Pitch and tempo check](results/cover.json)

This command uses the separate [ACE-Step 1.5 Turbo model](https://huggingface.co/ACE-Music/Ace-Step1.5/tree/19671f406d603126926c1b7e2adc169acbcade22) with the MLX implementation in Flash. The download is about 6.3 GB. The recording supplies the music codes. No Flash weights, adapter or language model are used.

```sh
python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download(
    "ACE-Music/Ace-Step1.5", revision="19671f406d603126926c1b7e2adc169acbcade22",
    local_dir="models/step15",
    allow_patterns=["Qwen3-Embedding-0.6B/*", "vae/*", "acestep-v15-turbo/config.json",
                    "acestep-v15-turbo/model.safetensors", "acestep-v15-turbo/silence_latent.pt"])
PYTHON
python cover.py recording.wav --caption "Instrumental marimba and soft upright bass, steady 120 BPM"
```

Use a recording you have permission to rearrange. Processing stays on the device. Input can be mono or stereo, 8 to 192 kHz, up to 10 minutes. The model pads to whole seconds and a minimum of 10 seconds. Only the new stereo WAV remains in `runs/covers` after a successful run. An interrupted process can leave temporary audio in the output directory.

`python check_cover.py` synthesizes a simple test phrase and runs a real cover. The output retained 32 of 32 dominant pitches and the estimated 120 BPM tempo, with 5.97 GiB peak MLX allocation on the M4. This tests one melody with a regular beat. Vocals, chords and long recordings still need listening tests.

## Experimental continuation adapters

Keep the original f4 for regular use. Neither candidate met the target of 5% lower mean join distance with at most a 1% increase on first windows.

| Mean join distance in dB | Original f4 | Mac adapter | Kaggle adapter |
| --- | ---: | ---: | ---: |
| 32 main renders | 2.823 | 2.820 | 2.807 |
| 8 reserved renders | 2.739 | 2.714 | 2.687 |

The Mac adapter trained for 64 steps on f4’s own preceding audio. Another 192 updates on a Kaggle T4 improved 60 of 96 joins against the original f4. Mean join distance fell by 0.54% on the main set and first-window distance rose by 0.39%. Both use four Euler passes. The comparison measures two seconds after each overlap against a 17-pass AB3 reference. Lower is closer.

Use one experimental adapter at a time with the original Flash DiT. Set `AFT_LORA` to its absolute path and omit `AFT_REFINE`. Each adapter includes the earlier updates. Applying it on top of the merged f4 would apply the original change twice.

[Mac checkpoint](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/tree/main/experiments/continuation) · [Kaggle checkpoint](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/tree/main/experiments/kaggle) · [Main scores](https://github.com/Gitguy268/lvw-music-f4/blob/main/results/kaggle.json) · [Reserved scores](https://github.com/Gitguy268/lvw-music-f4/blob/main/results/kaggle-reserve.json)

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

To fit just the correction, use the downloaded `release/adapter.safetensors` as `ckpt/adapter-01000.safetensors` with the training and held-out data. Data generation, LoRA training and the song comparisons resume from disk. `python3 selftest.py` checks the adapter format and the grid without models.

| File | What it does |
| --- | --- |
| `hook/aft.py` | Patches the upstream MLX DiT worker: records teacher windows, sets steps and solver, adds an adapter at load |
| `make_data.py` | Runs the upstream pipeline on the built-in examples with the hook recording |
| `train.py` | Trains the LoRA in PyTorch on MPS |
| `refine.py` | Fits the correction and scores it against the original f4 |
| `gate.py` | Scores student and baselines against the teacher on held-out windows (MLX) |
| `bench.py` | Times PyTorch eager, `torch.compile` and float16 |
| `merge.py` | Writes the drop-in `dit/` folder |

<details>
<summary>Reproduce the continuation and playback tests on Apple silicon</summary>

Use clean shell settings without any <code>AFT_*</code> variables. Start from the published f4 adapter, the original training and held-out sessions, and a merged f4 in <code>merged/dit</code>. See [Faster WAV export](#faster-wav-export) for the merged weights.

```sh
python check_mlx.py
python continuations.py
python train.py --continue-from release/adapter.safetensors --out ckpt/joins \
  --data data/continuations --steps 64 --lr 3e-5 --save-every 16
python compare.py pilot
python speed.py
python compare.py quality
python compare.py main
python compare.py reserve
python compare.py ab3
```

The initial comparisons used Flash [`7b52555`](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/7b525551f3419b2e106d848f5ed413a2f0b0c84a). The new preview and replay samples use `122a390`.

The continuation run uses 16 training songs. It replaces each teacher reference with the preceding f4 window. The loss gives half the weight to the full editable region and half to the 16 editable overlap frames plus 50 new frames. Training visits each of the four Euler positions once per song.

The main test uses 16 unseen prompts with two seeds each. Eight more prompts use a third seed for a separate final check. The pilot and quality tests reuse the first seed from two main prompts. The extended eight-pass test uses that seed for all 16 main prompts. Scores compare the same music tokens, condition, seed and duration against the original Flash DiT at 17 AB3 passes. Each render uses its own previous audio. Join scores cover two seconds after the overlap ends at 30.72, 51.20 and 71.68 seconds.

Completed sessions are under <code>runs/comparison</code>. Use a fresh directory when changing the models or prompts. The five timed songs each use a saved 52 second score after a separate warm-up. The three minute test includes composition. The playback buffer measures how long the player would have to wait after receiving the first packet to avoid running out of audio.

</details>

<details>
<summary>Continue training on Kaggle with the CLI</summary>

Start after the 64-step run above, with the original training windows on disk. Use Kaggle CLI 2.2.5 with a signed-in account. The commands below create a private dataset and launch one private GPU script with internet access for downloading dependencies and the pinned base model. The job consumes GPU quota.

```sh
kaggle quota
mkdir -p logs/kaggle/input
kaggle datasets init -p logs/kaggle/input
python kaggle_data.py
kaggle datasets create -p logs/kaggle/input --ignore-patterns '._*'
owner=$(python -c 'import json; print(json.load(open("logs/kaggle/input/dataset-metadata.json"))["id"].split("/")[0])')
kaggle datasets status "$owner/lvw-f4-training-windows"
```

When the dataset is ready, submit the script once and follow its logs.

```sh
kaggle kernels push -p logs/kaggle/job --accelerator NvidiaTeslaT4 -t 7200
kaggle kernels logs -f "$owner/lvw-f4-continuation-training"
kaggle kernels status "$owner/lvw-f4-continuation-training"
```

After the status changes to complete, download the final adapter and training log to the Mac. Use the same baseline sessions for both comparisons.

```sh
kaggle kernels output "$owner/lvw-f4-continuation-training" -p ckpt/kaggle \
  --file-pattern '^(adapter-00192\.safetensors|train\.jsonl)$'
python compare.py kaggle
python compare.py kaggle-reserve
```

The archive contains numeric training windows and text embeddings, the initial adapter and notices. Keep these private. The additional 192 steps use one T4 in float32, batch size one, AdamW and a fresh learning rate schedule with a maximum setting of 0.000008. The 16 f4 context windows are mixed with 32 more training songs using teacher context. Each window is seen at all four Euler positions. See the [training log](results/kaggle-train.jsonl).

</details>

## Licence

The code here is Apache-2.0 ([LICENSE](LICENSE)). The adapter, correction and merged DiT were trained on outputs of ACE Music v1 Flash, so they are Model Derivatives under the [ACE Music v1 Flash Community License Agreement](LICENSE-MODEL), with its use policy, attribution and commercial terms. See [NOTICE](NOTICE).

ACE Music: https://acemusic.ai
