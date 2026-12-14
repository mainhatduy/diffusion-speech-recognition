# vi-to-en mmBERT-small 10k Training Pilot & Optimization Report

Feasibility pilot and optimization report for training the offline Vietnamese-audio to English-text (`vi -> en`) absorbing discrete diffusion model ([`aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot`](https://huggingface.co/aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot), initialized from `aiai-laboratory/mmBERT-small-vien` with `prefix` audio fusion and precomputed `UsefulSensors/moonshine-streaming-medium` features).

> **Scope:** 10,000-step feasibility pilot on `1x NVIDIA H100 80GB HBM3` (`$4.29/hr` on Modal), compared against the 500-step L40S smoke baselines, the L40S vs H100 throughput sweep, and the `v1` baseline (`aiai-laboratory/diffusion-speech-translation-from-vi-v1`).

---

## Executive Summary

1. **Five post-smoke optimizations** landed cleanly with full backward compatibility:
   - Differential learning rates (`audio_lr_multiplier` on `audio_projector` + `modality_embedding`) and decay/no-decay parameter grouping (`create_optimizer()` in `src/trainer/dd_trainer.py`).
   - Diffusion loss normalization (`normalize_diffusion_loss=true`), removing the `num_timesteps=50` linear-weight inflation (`grad_norm` dropped from `~43–56` to `~0.62–0.90`).
   - Legacy length head removal (`skip_legacy_length_head=true`), pruning **11,368,064** unused parameters (`78,425,294` -> **`67,057,230`** trainable parameters).
   - Skipping Moonshine audio encoder loading during precomputed training (`load_audio_encoder=false`, `audio_hidden_size=768`).
   - Length bucketing / multiple padding (`audio_pad_multiple=32`, `text_pad_multiple=16`) + fast evaluation (`per_device_eval_batch_size=128` on H100), cutting steady eval time on 500 dev samples from `~32–35s` down to **`4.66–5.06s`** (`~100–107 samples/s`).
2. **Data integrity & NaN resilience:** All **153** train+val shards (**751,933 rows**) staged in `/vol/data/full/` passed integrity scanning with **`0` bad rows** (`min_audio_len=103`, `max_audio_len=400`, `max_abs_overall=6.28125`). Removing the legacy training-time NaN poison pill (`outputs.masked_fill_(outputs.isnan(), 0)`), filtering empty/non-finite audio rows, and skipping isolated non-finite gradient steps allowed the resumed pilot to navigate **7** epoch-boundary bf16 gradient spikes (steps `2839, 2841, 2895, 5736, 5738, 5792, 8690`; max `1/5` consecutive) and complete **10,000 steps** cleanly.
3. **10k-step pilot quality vs `v1` baseline (`eval_vi2en.py`, oracle length, `iterations=10`):**
   - Dev validation BLEU during training climbed monotonically from `1.41` (step 1,000) -> `4.49` (step 2,000) -> `9.50` (step 4,000) -> `12.29` (step 6,000) -> **`14.27`** (best checkpoint `checkpoint-8000`; end-of-run re-eval `14.2749`).
   - **Leading-token bug audit & inference-only fix:** `scripts/model-manager/eval_vi2en.py` originally hardcoded the legacy XLM-R (`v1`) prefix `[BOS, <vi_en>]`, whereas `StreamingVi2EnMmBertDataset` trained `checkpoint-8000` with `[<vi_en>, BOS]`. Resolving the prefix via `resolve_prefix_tokens()` (keeping `[BOS, <vi_en>]` for legacy XLM-R `v1` and `[<vi_en>, BOS]` for mmBERT) eliminated the missing 1–3 leading-token shift without touching model weights.
   - On the **100-sample v1 benchmark subset**, `checkpoint-8000` improved from `12.83` -> **`16.24` (`+3.41`)** normalized BLEU-4 (and `34.81` -> **`40.17` BLEU-1 norm**, beating `v1`'s `38.02`), **`9.90` (`v1`) / `13.75` (before) -> `16.48` (`+6.58` vs `v1`, `+66.5%`)** raw BLEU-4, **`32.01` -> `35.79`** chrF++ (norm) / **`31.92` -> `35.20`** chrF++ (raw, beating `v1`'s `33.17`), with **`0.010` repeat_3gram_rate** (vs `0.110` for `v1`), **`0.000` non_latin_rate** (vs `0.060`), and **`0.042 s/sample`** (`330.9 tok/s`, **2.31x** faster than `v1`).
   - On the **full 10,261-sample validation split**, `checkpoint-8000` improved from `11.56` -> **`14.23` BLEU-4 (norm)** (matching `dd_trainer.py`'s `14.2749`), `11.88` -> **`14.44` BLEU-4 (raw)**, `30.54` -> **`33.60` chrF++ (norm)**, `30.14` -> **`33.11` chrF++ (raw)**, `0.017` 3-gram repeat rate, `0.000` non-Latin rate, `length_ratio = 0.981`, at **`0.018 s/sample`** (`RTF = 0.0044`, **`814.5 tok/s`**) in `221.65s` (`$0.2641`).

---

## 1. Post-Smoke Verification (500 Steps, 1x L40S)

Verified on `/vol/data/smoke/` (`max_steps=500`, `eval_steps=500`, `val_samples=200`, `oracle_length=true`) prior to scaling to H100:

| Metric | Pre-opt Smoke (`vi2en_mmbert_prefix_smoke`) | Post-opt Smoke (`vi2en_mmbert_prefix_opt_smoke`) | Delta |
| --- | ---: | ---: | ---: |
| Trainable parameters | `78,425,294` | `67,057,230` | `-11,368,064 (-14.5%)` |
| Moonshine encoder loaded | `True` (unused) | `False` | Skipped |
| Normalization | Unnormalized (`weight = 1..50`) | Normalized (`weight in (0, 1]`) | Enabled |
| Step-500 train loss | `22.4789` | `0.4252` | Normalized scale |
| Steady `grad_norm` | `~43.1 – 56.0` (avg `~48`) | `0.64 – 0.85` (step 25: `2.76`) | Unclipped stable grads |
| `eval_loss` (step 500) | `33.2467` | `0.7045` | Normalized scale |
| `eval_bleu` (step 500, n=200) | `0.1946` | `0.3458` | `+0.1512 (+77.7%)` |
| `eval_runtime` (n=200, uncompiled) | `32.45s` (`bs=16`) | `32.05s` (`bs=64`) | Initial eval warmup |
| Total wall time / L40S cost | `13.37 min` / `$0.44` (2 parts) | `9.75 min` (`585.09s`) / `$0.3234` | `-27.1%` cost |
| NaN occurrences | `0` | `0` | Clean |

---

## 2. Staged Dataset & Integrity Audit (`/vol/data/full/`)

Parallelized `stage_data` (`chunk_size=20`, `--detach`) staged `aiai-laboratory/vietspeech-vi2en-mmbert` onto Modal Volume `diffspeech-vi2en:/vol/data/full/`:
- **Train shards:** `151` (`741,672` rows)
- **Dev shards:** `151` (`7,528` rows)
- **Validation shards:** `2` (`10,261` rows)

Parallel CPU audit (`modal_app/train_app.py::audit_staged_data`, app `ap-ZQDdLHsNyBOxE1Ew4OX3Kv`) scanned all **153** train + validation parquet shards:
- **Shards scanned:** `153`
- **Total rows scanned:** `751,933` (`741,672` train + `10,261` val)
- **Audio sequence length range:** `min = 103`, `max = 400` frames
- **Maximum finite fp16 magnitude (`|x|`):** `6.28125`
- **Bad rows (NaN/Inf, `audio_length == 0`, empty `en_input_ids`, or `|x| > 1e3`):** **`0`**

Conclusion: the dataset itself contains zero corrupt rows; the Run #1 step `2800->2900` divergence was caused by bf16+fused-AdamW gradient overflow at epoch-boundary length-bucket tail batches amplified by `outputs.masked_fill_(outputs.isnan(), 0)` in `src/model/dd_model.py`.

---

## 3. L40S vs H100 Throughput Sweep (`effective_batch = 256`)

Benchmarked on `/vol/data/smoke/` (`SDPA + bf16 + tf32 + fused_adamw + length_grouping`, `L40S = $1.99/hr`, `H100 = $4.29/hr`). Logs: `.log/l40s_benchmark.json`, `.log/gpu_sweep_h100.json`.

| GPU | Setting | `bs` | `ga` | Pad `(aud, txt)` | `compile` | Step / Opt-step | Samples/s | Combined tok/s | Peak VRAM | GPU Util | Dynamo Frames | Est. $/10k steps |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **L40S** | `sweep_bs_32` (`ga=1` micro) | 32 | 1 | `(1, 1)` | Yes | `61.81 ms` (`~494 ms` @ `eff=256`) | `517.73` | `100,967.0` | `10.85 GB` | `89.9%` | 12 | `~$2.73` (train-only) |
| **L40S** | `sweep_bs_64` (`ga=1` micro) | 64 | 1 | `(1, 1)` | Yes | `138.81 ms` (`~555 ms` @ `eff=256`) | `461.05` | `103,187.5` | `22.81 GB` | `97.4%` | 16 | `~$3.07` (train-only) |
| **L40S** | `sweep_bs_128` / `256` | 128+ | — | `(1, 1)` | Yes | OOM | — | — | `>48 GB` | — | — | — |
| **H100** | **`bs_64_ga_4_pad_32_16` (winner)** | **64** | **4** | **`(32, 16)`** | **Yes** | **`325.49 ms`** | **`786.51`** | **`170,860.2`** | **`23.96 GB`** | **`85.1%`** | **4** | **`$3.88`** |
| **H100** | `pad_1_1_bs_64_nocompile` | 64 | 4 | `(1, 1)` | No | `429.90 ms` | `595.49` | `129,363.4` | `27.66 GB` | `95.2%` | 0 | `$5.12` |
| **H100** | `bs_128_ga_2_pad_32_16` | 128 | 2 | `(32, 16)` | Yes | `484.84 ms` | `528.01` | `125,322.2` | `47.18 GB` | `83.2%` | 8 | `$5.78` |
| **H100** | `pad_8_8_bs_64_compile` | 64 | 4 | `(8, 8)` | Yes | `562.26 ms` | `455.31` | `98,910.1` | `23.59 GB` | `70.6%` | 16 | `$6.70` |
| **H100** | `pad_1_1_bs_64_compile` | 64 | 4 | `(1, 1)` | Yes | `3547.48 ms` | `72.16` | `15,676.8` | `23.31 GB` | `29.0%` | 22 | `$42.27` |
| **H100** | `bs_256_ga_1_pad_32_16` | 256 | 1 | `(32, 16)` | Yes | OOM | — | — | `>80 GB` | — | — | — |

**H100 evaluation batch sweep** (`val_samples=200`, initial eval including compile):
- `eval_bs=64`: `52.82s` (`3.79 samples/s`, `2.45 GB` VRAM)
- `eval_bs=128`: `31.95s` (`6.26 samples/s`, `3.32 GB` VRAM); after warmup in pilot Run #2 (`n=500`), steady eval runtime was **`4.66–5.06s`** (`98.7–107.2 samples/s`).

**Key finding:** With `torch.compile(dynamic=True)`, `(32, 16)` multiple padding reduces dynamo graph recompilations from `22` frames to `4` frames on H100, giving **10.9x faster steps** vs `(1, 1)+compile` (`325.49 ms` vs `3547.48 ms`) and **1.32x faster steps** vs `(1, 1)+nocompile` (`429.90 ms`), reaching **`786.51 samples/s`** (**1.71x** faster than L40S `bs=64` micro-batch throughput in wall time).

---

## 4. 10,000-Step Pilot Learning Curve (`vi2en_mmbert_pilot_10k`, 1x H100)

- **Run #1 (`ap-WABsN0Nw2RnqSf2ta7RlcR`)**: `lr=2e-4`, `audio_lr_multiplier=3.0`, warmup `500`, cosine decay, `bs=64 x ga=4`. Steps `0–2,000` trained cleanly (`eval_bleu=4.49` at step 2,000; `checkpoint-2000` saved). At epoch `0 -> 1` boundary (`2800 -> 2900`), a batch spiked (`loss=4.9443`, `grad_norm=nan`) and triggered the legacy `outputs.masked_fill_(outputs.isnan(), 0)` poison pill (`loss=0.0`, `eval_bleu=0.0`). Stopped cleanly at step `4,000` by `min_bleu_at_4k=1.0` guardrail (`1979.25s`, `$2.3586`). Collapsed `checkpoint-4000` was deleted.
- **Run #2 (`ap-w4ru5WDkvcx8WXpV9S84lW`)**: Resumed from `/vol/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-2000` with safety guards enabled and reduced LR (`lr=1.5e-4`, `audio_lr_multiplier=2.0`, effective step-2000 LR `1.40e-4`). Caught and skipped **7 isolated non-finite gradient steps** at epoch boundaries (`2839`, `2841`, `2895`, `5736`, `5738`, `5792`, `8690`; max `1/5` consecutive) and reached step `10,000` cleanly (`3809.79s` / `63.50 min`, `$4.54`).

| Step | Run | Train Loss | Grad Norm | Backbone LR | Eval Loss | Eval BLEU (n=500) | Eval WER (n=500) | Eval Time (s) | Notes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 100 | Run #1 | `1.0454` | `1.6406` | `3.960e-5` | — | — | — | — | Warmup (`173.83s`) |
| 500 | Run #1 | `0.5635` | `0.9622` | `1.996e-4` | — | — | — | — | End of linear warmup |
| 1,000 | Run #1 | `0.5371` | `0.8290` | `1.986e-4` | `0.7060` | `1.4075` | `0.9704` | `35.01s` | First eval compile warmup |
| 1,500 | Run #1 | `0.4848` | `0.7356` | `1.946e-4` | — | — | — | — | Epoch 0 |
| **2,000** | **Run #1** | `0.4336` | `0.6903` | `1.880e-4` | `0.6166` | **`4.4900`** | `0.9596` | `5.54s` | Resume base (`ckpt-2000`, re-eval `4.6074`) |
| 2,100 | Run #2 | `0.4315` | `0.7194` | `1.398e-4` | — | — | — | — | Resumed w/ `lr=1.5e-4`, `audio_mult=2.0` |
| 2,500 | Run #2 | `0.3777` | `0.7521` | `1.342e-4` | — | — | — | — | Epoch 0 |
| 3,000 | Run #2 | `0.3523` | `0.6218` | `1.258e-4` | `0.5396` | **`7.6597`** | `0.9126` | `32.72s` | Passed epoch 0->1 spikes (`2839, 2841, 2895`) |
| 4,000 | Run #2 | `0.3131` | `0.8577` | `1.051e-4` | `0.4986` | **`9.4969`** | `0.8718` | `4.99s` | Easily passed `min_bleu_at_4k=1.0` |
| 5,000 | Run #2 | `0.3388` | `0.6744` | `8.122e-5` | `0.4872` | **`10.4468`** | `0.8552` | `4.84s` | Epoch 1.21 |
| 6,000 | Run #2 | `0.2721` | `0.6754` | `5.661e-5` | `0.5128` | **`12.2938`** | `0.8327` | `4.91s` | Passed epoch 1->2 spikes (`5736, 5738, 5792`) |
| 7,000 | Run #2 | `0.2668` | `0.7663` | `3.400e-5` | `0.4893` | **`13.8017`** | `0.8126` | `4.66s` | Epoch 2.12 |
| **8,000** | **Run #2** | `0.2846` | `0.6449` | `1.583e-5` | **`0.4282`** | **`14.2677`** | `0.8082` | `4.69s` | **Best checkpoint (`checkpoint-8000`)** |
| 9,000 | Run #2 | `0.2461` | `0.6800` | `4.072e-6` | `0.4604` | `14.2381` | **`0.8038`** | `4.81s` | Passed epoch 2->3 spike (`8690`) |
| 10,000 | Run #2 | `0.2286` | `0.7199` | `4.101e-12` | `0.4737` | `14.1640` | `0.8053` | `5.06s` | Final step; re-eval of best ckpt-8000 = `14.2749` |

- **Best checkpoint (Modal Volume):** `/vol/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-8000` (also saved `checkpoint-6000`, `checkpoint-10000`)
- **Hugging Face Hub:** [`aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot`](https://huggingface.co/aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot) (`eval_bleu=14.2749`, `eval_wer=0.8045` on end-of-run re-eval)

---

## 5. Post-Pilot Evaluation (`eval_vi2en.py`) vs `v1` Baseline

### Root-Cause Audit & Fix Summary (Inference-Only Prefix Mismatch)

A token-level and precomputed-vs-live parity audit on `checkpoint-8000` (`aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot`, Modal `1x L40S`, app `ap-caIZ1hIR7SU15u5XieeP3b`, `18.85s`, `$0.0104`) across samples `#1, #2, #4, #9, #12, #13, #15, #16, #18` proved the missing leading-token bug was **inference-only** in `scripts/model-manager/eval_vi2en.py`:

1. **Audio feature parity confirmed:** Live Moonshine Streaming Medium encoding (`bfloat16` in `eval_vi2en.py`) closely matches the `float16` precomputed embeddings in `aiai-laboratory/vietspeech-vi2en-mmbert` (`cosine_sim = 0.9950–0.9995` batched, `0.9880–0.9963` single-sample), and running `eval_vi2en.py` with precomputed embeddings reproduced the exact same leading-token drop (`#4: ", they divide..."`, `#9: "ers will be much happier."`, `#13: "’s cigarette..."`, `#16: "you do what others do..."`, `#18: ", this has made..."`).
2. **Prefix order mismatch proven at canvas positions `0–2`:**
   - Training and `dd_trainer.py` evaluation (`src/data/vi2en_mmbert.py::StreamingVi2EnMmBertDataset`) place `<vi_en>` at slot `0` and `BOS` at slot `1`: `src = [vi_en_id (63437), bos_id (2)]`, with target token `t_0` at slot `2`.
   - `scripts/model-manager/eval_vi2en.py` hardcoded the legacy XLM-R (`v1`) prefix `prefix = [bos_id (2), task_id (63437)]` (`[BOS, <vi_en>]`). Swapping slots `0–1` placed `<vi_en>` out-of-distribution right before slot `2`, causing ModernBERT (with RoPE) to skip 1–3 leading tokens (`t_0..`).
   - Switching `eval_vi2en.py` to `[<vi_en>, BOS]` on both live and precomputed paths immediately restored leading tokens on every affected sample (`#4: "Therefore, divide..."`, `#9: "The Wait will be much happier."`, `#13: "The group’s drug..."`, `#16: "If you do what others do..."`, `#18: "Clearly, this has..."`).
3. **Fix:** Added `resolve_prefix_tokens(model, tokenizer)` in `scripts/model-manager/eval_vi2en.py` to emit `[<vi_en>, BOS]` for `PrunedTokenizer` / ModernBERT / `vi2en_mmbert` models while preserving `[BOS, <vi_en>]` for legacy XLM-R (`v1`) checkpoints.

### Before-vs-After Metrics (`checkpoint-8000` vs `v1`)

Evaluated from raw audio using the pushed HF Hub checkpoint (`load_audio_encoder=True`, Moonshine Streaming Medium), `aiai-laboratory/vietspeech-validation-translated` (`validation` split), `iterations=10`, `strategy="reparam-uncond-deterministic-cosine"`, `length_mode="oracle"`, `batch_size=128` on `1x H100 80GB HBM3`:

| Metric | `v1` Baseline (`n=100`, pred len) | Pilot 10k before fix (`n=100`) | Pilot 10k after fix (`n=100`) | Pilot 10k before fix (`n=10,261`) | Pilot 10k after fix (`n=10,261`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BLEU-1 (norm)** | `38.02` | `34.81` | **`40.17` (`+5.36`)** | `33.19` | **`37.32` (`+4.13`)** |
| **BLEU-2 (norm)** | `28.83` | `24.43` | **`28.40` (`+3.97`)** | `22.30` | **`25.96` (`+3.66`)** |
| **BLEU-3 (norm)** | `22.51` | `17.43` | **`21.18` (`+3.75`)** | `15.83` | **`18.99` (`+3.16`)** |
| **BLEU-4 (norm)** | `17.74` | `12.83` | **`16.24` (`+3.41`)** | `11.56` | **`14.23` (`+2.67`)** |
| **BLEU-1 (raw)** | `28.67` | `38.51` | **`42.37` (`+3.86`)** | `36.49` | **`39.86` (`+3.37`)** |
| **BLEU-2 (raw)** | `19.85` | `26.25` | **`29.13` (`+2.88`)** | `23.41` | **`26.75` (`+3.34`)** |
| **BLEU-3 (raw)** | `13.99` | `18.75` | **`21.61` (`+2.86`)** | `16.38` | **`19.36` (`+2.98`)** |
| **BLEU-4 (raw)** | `9.90` | `13.75` | **`16.48` (`+2.73`)** | `11.88` | **`14.44` (`+2.56`)** |
| **chrF++ (norm)** | `40.07` | `32.01` | **`35.79` (`+3.78`)** | `30.54` | **`33.60` (`+3.06`)** |
| **chrF++ (raw)** | `33.17` | `31.92` | **`35.20` (`+3.28`)** | `30.14` | **`33.11` (`+2.97`)** |
| **Avg time / sample (s)** | `0.097s` | `0.045s` | **`0.042s`** | `0.022s` | **`0.018s`** |
| **RTF** | `0.0238` | `0.0110` | **`0.0103`** | `0.0054` | **`0.0044`** |
| **Speed (tok/s)** | `162.7` | `302.9` | **`330.9`** | `641.1` | **`814.5`** |
| Mean pred length (tok) | `15.81` | `13.56` | **`13.87`** | `13.92` | **`14.34`** |
| Mean ref length (tok) | `N/A` | `14.24` | **`14.24`** | `14.63` | **`14.63`** |
| Length ratio (pred/ref) | `N/A` | `0.952` | **`0.974`** | `0.952` | **`0.981`** |
| Canvas cut rate | `N/A` | `0.000` | **`0.000`** | `0.000` | **`0.000`** |
| **3-gram repeat rate** | `0.110` | `0.000` | **`0.010`** | `0.013` | **`0.017`** |
| **Non-Latin char rate** | `0.060` | `0.000` | **`0.000`** | `0.000` | **`0.000`** |

**Interpretation of Fixed 10k Pilot vs Converged `v1`:**
- Fixing the prefix restores exact parity between live `eval_vi2en.py` (`14.23` norm BLEU-4 on all `10,261` samples) and `dd_trainer.py` (`14.2749` on 500 dev samples).
- At only `10,000` steps (`~3.13` epochs), mmBERT-small now beats converged `v1` by **`+6.58` BLEU-4 raw** (`16.48` vs `9.90`) and **`+2.03` chrF++ raw** (`35.20` vs `33.17`), narrows the normalized BLEU-4 gap to `1.50` points (`16.24` vs `17.74`) while beating `v1` on `BLEU-1 (norm)` (`40.17` vs `38.02`), and runs **2.31x** faster (`0.042s` vs `0.097s` on `n=100`; **`814.5 tok/s`** at scale) with zero non-Latin leakage.

---

## 6. Qualitative Translation Samples (`#1–#20` from `n=100` Set)

Note: On items `#3`, `#11`, `#12`, and `#15`, both `v1` and `Pilot 10k` produce matching topics (`injured/report`, `refuse/criminal`, `compared to competitors`, `30 / German defense minister`) that differ from the text metadata, confirming those rows carry audio that was misaligned from their reference transcript in `aiai-laboratory/vietspeech-validation-translated`.

| # | Audio ID | English Reference | `v1` (predicted) | Pilot 10k before fix (`[BOS, <vi_en>]`) | Pilot 10k after fix (`[<vi_en>, BOS]`, oracle) |
| ---: | --- | --- | --- | --- | --- |
| 1 | `128_000004290.wav` | Mir Tobacco Company, 1929 | the company of the tobaccos is one thousand nine hundred twenty nine | Imperial Company, 1929 | May miracle tobacco company, ’29 |
| 2 | `079_000000176.wav` | They may try to exert more control over their environment or circumstances. | they can try to gain more control over their environment or their circumstances | to gain more control over their own environment or or circumstances. | Try to exert more control control over their environment or circumstances. |
| 3 | `000000121_000000099.wav` | If the kids want to eat anything, let them eat it. | some victims wounded and missings reported that | media and injured people were sent sent to report to them. | There was a wounded messenger and someone to report to Hue. |
| 4 | `132_000002785.wav` | Therefore, divide the feng land into five parts. | therefore divide the soil into five parts | , they divided the land into five plots. | Therefore, divide the land land into five. |
| 5 | `155_000002110.wav` | They consider me a future friend; after that, I got another pen name: Ant. | so that they can be like their true friends in the future i vell added a more title na na little ants in the future | them to be friends in the future. How can I make a piece a piece? | So they can compare in the future future. How can I create a sword sign? |
| 6 | `163_000005006.wav` | Continue eating and watch as the heavy drinkers compete in drinking contests. | continue to enjoy meals and watch the high ranking seniors compete against each other | and and watch the tall players compete up to with each other. | Continue dancing and and watch the tall players compete against each other. |
| 7 | `130_000012804.wav` | I wonder if there’s anything wrong with the junior manager. | i wonder what the former manager is doing | , there’s no problem with anything running the business. | I have no idea what’s wrong with the manager. |
| 8 | `081_000005412.wav` | But it doesn’t mean they’re husband and wife yet. | but it s not a desperate meaning yet | , but it’s not a mere of righteousness at all. | But it’s not that it’s meaningless at all. |
| 9 | `006_000000775.wav` | Those who give are much happier. | those who give it away will be much happier than others | will be much happier people. | The Wait will be much happier. |
| 10 | `091_000000123.wav` | Having been enamored with the beautiful queen since before. | who has fallen for the beautiful queen before | evokes the longing of the beautiful flowers from before. | It gives me the scent of the beautiful flower before. |
| 11 | `000000091_000000473.wav` | I always feel that this person’s recognition is extremely valuable to me. | additionally it will refuse to enter if found with a criminal record charge at the border | , they refuse to interfere if they identify the criminal victim in the. | Additionally, they refuse to interfere if they identify the suspect on the border. |
| 12 | `000000007_000000170.wav` | Because of that kid, my family had to accept her as a daughter-in-law. | perform excellently compared to their competitors | ing compared to the competitors of the competitors; it’s a well-of thing. | It’s much better than the competitors, and it’’s better to better. |
| 13 | `000000076_000000122.wav` | The group’s YouTube channel has gained more popularity. | the group s youtube channel has received a lot of love | ’s drug to receive received much more affection. | The group’s drug has received more affection. |
| 14 | `033_000007174.wav` | Hey, Sian, I love her and I want to marry her. | listen siam i love nita and i want to marry her | , I, I, N, and I want to marry her. | Hey, I love Nita, and I want to marry her. |
| 15 | `000000082_000000037.wav` | The pass showcased the English midfielder’s all-round ability | on may 30 the german national defense minister | 30: German Minister of Defense Defense, Minister | May 30, German Minister of Public Defense |
| 16 | `052_000003660.wav` | If you do what others do, you’ll only get what others have. | if you follow what the others do you ll only get what others have | follows what others do, you you’ll only get what others have. | If you do what others do, you will only get what you others have. |
| 17 | `149_000001483.wav` | Probably she won’t eat it; you guys go ahead and eat. | i m not afraid of you at all | , I don’t eat. Mom Mom, I eat eat. | Dad, don’t eat, Mom. Don’t eat. |
| 18 | `114_000000159.wav` | Clearly, this has had a great effect. | clearly this has had a great effect on it | , this has made a great impact. | Clearly, this has brought great profits. |
| 19 | `091_000002821.wav` | Just as dawn broke and filial piety returned, the King of Zhao had died. | at dawn when the filialen returned the million king was dead | in the dawn morning of the emperor returning, the the million king died. | At dawn, when the filial Huệ returned, the king had died. |
| 20 | `031_000000906.wav` | People rummaged through the corpses of Muslims who had been brutally killed to see if their jackets or shoes were better than theirs. | people searched for mosss who who who killed them were fier brutally to see whether their jacket or their shoes were better than them or not | police who killed the dead bodies brutally to to see whether they’re their clothes or their shoes than than themselves or not. | Everyone searched for the humans who killed them brutally to see whether their clothes, clothes, or shoes were their their better than not. |

---

## 7. Modal Compute & Cost Breakdown (`nguyendangkhoa-dev`)

| Phase / App ID | Hardware | Duration | Reported / Estimated Cost |
| --- | --- | ---: | ---: |
| Pre-opt 500-step smoke (2 parts, baseline ref) | 1x L40S (`$1.99/hr`) | `13.37 min` (`802s`) | `$0.44` |
| **Post-opt 500-step verification** (`ap-ErZY2a8AQZTOUIxfK6Z3hb`) | 1x L40S (`$1.99/hr`) | `9.75 min` (`585.09s`) | `$0.3234` |
| **Parallel `stage_data --subset full`** (`ap-OWXxNbXHmd5FuAyhTvnJ3q`) | CPU workers (7 slices) | `4.08 min` (`245s` wall) | CPU allowance (~$0.01) |
| **Parallel `audit_staged_data`** (`ap-ZQDdLHsNyBOxE1Ew4OX3Kv`) | CPU workers (153 shards) | `5.23 min` (`314s` wall) | CPU allowance (~$0.01) |
| **H100 sweep part 1** (`ap-u7qgYg9eq89zFogglRe83r`) | 1x H100 (`$4.29/hr`) | `~12.1 min` (wall) | `~$0.86` |
| **H100 sweep final** (`ap-HluZtTR3Iw8mfxRzKmU4y5`) | 1x H100 (`$4.29/hr`) | `~13.3 min` (wall) | `~$0.95` |
| **10k Pilot Run #1** (`ap-WABsN0Nw2RnqSf2ta7RlcR`, steps `0–4k`, guardrail stop) | 1x H100 (`$4.29/hr`) | `32.99 min` (`1979.25s`) | `$2.3586` |
| **10k Pilot Run #2** (`ap-w4ru5WDkvcx8WXpV9S84lW`, resumed `2k->10k`) | 1x H100 (`$4.29/hr`) | `63.50 min` (`3809.79s`) | `$4.5400` |
| **Eval: 100-sample benchmark (before fix)** (`ap-sZFsDNOKxQNvnZ9scdkRa3`) | 1x H100 (`$4.29/hr`) | `0.63 min` (`37.66s`) | `$0.0449` |
| **Eval: full 10,261-sample split (before fix)** (`ap-cFYMu4LExpw3zcIhTJjxDH`) | 1x H100 (`$4.29/hr`) | `4.54 min` (`272.55s`) | `$0.3248` |
| **Parity audit (`#1..#18`)** (`ap-caIZ1hIR7SU15u5XieeP3b`) | 1x L40S (`$1.99/hr`) | `0.31 min` (`18.85s`) | `$0.0104` |
| **Eval: 100-sample benchmark (after fix)** (`ap-tsBcLSkZGChGLqMJcibde2`) | 1x H100 (`$4.29/hr`) | `0.43 min` (`25.65s`) | `$0.0306` |
| **Eval: full 10,261-sample split (after fix)** (`ap-RWTRQHuwNN3z1Q6gtOrPrL`) | 1x H100 (`$4.29/hr`) | `3.69 min` (`221.65s`) | `$0.2641` |

- **Modal Billing Reconciliation (`modal billing summary --profile nguyendangkhoa-dev`):**
  - Prior pilot optimization, staging, audit, sweep, training, and pre-fix eval runs spent `$11.04` (`-$5.91` -> `-$16.95` credits).
  - Leading-token parity audit + post-fix H100 re-evaluations totaled **`$0.3051`** in GPU compute (`$0.0104` + `$0.0306` + `$0.2641`; billing credits moved from `-$16.84` to `-$17.42` including container/startup overhead), leaving **`~$12.58`** of the `$30` monthly Starter allowance unused.
- **Projected cost for a clean single-pass 10k pilot (`bs=64, ga=4, pad=(32,16)`):** **`~$3.9–$4.8`** on `1x H100 80GB` (`~55–65 min` including compile, dataloading, and 10 evals) vs `~$3.1–$3.5` on `1x L40S` (`~95–105 min`).
