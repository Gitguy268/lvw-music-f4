# Progress

Goal (2026-12-13): keep ACE Music v1 Flash in Python, make its DiT faster, train a small student on this
Mac (M4, 16 GB), store on SDrive, publish code on GitHub and weights on Hugging Face (both public).

## Plan

1. `make_data.py heldout` then `make_data.py train`: real songs from the built-in examples (52 s each,
   3 DiT windows: first, continuation, tail). `hook/aft.py` records each window's teacher states (AB3,
   16 intervals, 17 forwards) at the nodes of the 4-step Euler grid. Train songs add 1 extra noise seed.
2. `train.py`: LoRA r32 on the DiT backbone (PyTorch MPS, checkpointing, 6.75 GB, ~11 s/step),
   1000 steps, adapters every 100 in `ckpt/`. Resumable from `ckpt/last.pt`.
3. `gate.py ckpt/adapter-01000.safetensors`: student-4 vs euler-4 vs ab3-8nfe against the teacher on
   held-out windows (latent RMSE, multi-res log-spectral distance). PASS = lsd ≥20% below euler-4
   and lower latent error. Listening files in `results/listen/`.
4. `bench.py`: PyTorch speed (eager bf16 / torch.compile / fp16) for teacher and student.
5. `merge.py` → drop-in `dit/`; publish.

## Status

- 2026-12-13 20:10 data generation started (logs/data-*.log). 1 song ≈ 4–5 min.
- 20:34 held-out data done (8 songs, 24 windows). Gate dry run with a 3-step adapter: teacher replay
  exact (latent err 0.0); euler-4 lsd 4.49 dB / latent 0.220; ab3-8nfe 2.48 dB / 0.079. Student must reach
  ≤3.59 dB. Gate takes ~30 min. Gate seconds now exclude text encoding.
- 21:20 train data restarted (resumable); a background waiter starts `train.py --steps 1000` when 70 songs
  are done (logs/train.log).
- 2026-12-14 02:10 train data done (70 songs, 418 windows); training 1000 steps 02:10–04:29.
- Gate on adapter-01000: PASS. student-4 lsd 3.13 dB / latent 0.134 (euler-4 4.49 / 0.220, ab3-8 2.48 / 0.079).
  Continuation windows 3.32 dB vs first 2.75. MLX 7.2 s vs teacher 28.6 s per window.
- Bench (PyTorch MPS): teacher 31.7 s, student 8.0 s; torch.compile fails on MPS (Inductor Metal SyntaxError);
  fp16 no faster. Whole song via pipeline with merged/dit: 1:42 vs ~3:00, 3.47 dB from the teacher's song.
- Published: GitHub Gitguy268/lvw-music-f4 (public). HF Lucasgitguy-co/LvW-Music-f4 (public, 2026-12-14): adapter, merged dit/, card, scores, samples; sizes checked against local.

## 2026-12-19

Updated the MLX setup from Flash 0.1.2 to 0.3.2 at `7b52555`. The Flash base remains `24af681`. Recording explicitly selects AB3 because upstream now defaults to midpoint. The f4 LoRA and merged DiT are unchanged.

Trained the optional 640 coefficient correction on 16 windows. The paired test passed on 24 held-out windows. The original f4 scores reproduced with the new runtime. The example command produced 576,000 stereo frames at 48 kHz in four Euler passes.

| Windows | f4 latent error | Refined latent error | f4 spectral distance | Refined spectral distance |
| --- | ---: | ---: | ---: | ---: |
| All 24 | 0.1343 | 0.1302 | 3.126 dB | 3.065 dB |
| 16 continuations including tails | 0.1408 | 0.1365 | 3.317 dB | 3.247 dB |

## 2026-12-20

| Mean join distance in dB | Original f4 | Mac adapter | Kaggle adapter |
| --- | ---: | ---: | ---: |
| 32 main renders | 2.823 | 2.820 | 2.807 |
| 8 reserved renders | 2.739 | 2.714 | 2.687 |

- Both continuation checkpoints missed the 5% target. The optional refinement and original weights remain unchanged.
- The faster WAV export passed the warm timing and waveform tests. Playing immediately failed the three minute buffering test.
- Eight-pass replay passed on 16 songs. The initial two-song pilot fell short. Midpoint was tested on the two pilot songs.
- The separate offline ACE-Step cover retained 32 out of 32 notes and 120 BPM on a synthesized phrase.
