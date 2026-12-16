# Phase 2 Report: `vi -> en` v2 Upgrades, Multi-Domain EnviT5 Data, and 1,000-Step L40S Ablation

## Executive Summary

- **Phase 2 Winner:** **`bridge2x` (`Candidate A`, `audio_downsample_factor=2`, `audio_projector_type="conv_mlp"`, `modernbert_local_attention=1024`)** selected for Phase 3 full training.
- **Controlled Validation Gains (`google/fleurs` `validation`, `n=361`, oracle length, unchunked):**
  - Overall normalized **BLEU-4 improved `+2.78` (`5.19 -> 7.97`)** and **raw BLEU-4 improved `+3.07` (`5.55 -> 8.62`)** in just 1,000 steps warm-started from `Pilot 10k checkpoint-8000`.
  - **chrF++ improved `+4.68` (`25.65 -> 30.33`)**, **3-gram repetition fell `42.9%` (`0.1939 -> 0.1108`)**, and batched throughput doubled **`231.7 -> 481.6 tok/s`**.
  - **Every duration bucket improved:** `<8s` `+2.98` (`8.34 -> 11.32`), `8-12s` `+3.50` (`7.10 -> 10.60`), `12-16s` `+2.84` (`3.80 -> 6.64`), and `>16s` `+1.26` (`1.91 -> 3.16`).
- **Compiled `bs=1` Latency (`1x NVIDIA L40S`, `torch.compile(mode="default", dynamic=True)`, `val[:50]`):**
  - **`bridge2x`:** **`128.03 ms` p50 / `131.04 ms` p95** (`RTF = 0.0108`), which is **`23.3%` faster p50** than Phase 1 `Pilot 10k` (`167.01 ms` / `178.97 ms`) and **`2.85x` faster p50 (`3.98x` faster p95)** than `Whisper+EnviT5` (`364.35 ms` / `521.33 ms`).
- **Budget & Coordinator Decision:**
  - Per coordinator ruling (`msg_c5b3fadb3a7d`, Option B + `<8s` short-clip gate `<= 0.5` BLEU-4 drop), because `bridge2x` beat `Pilot 10k checkpoint-8000` by `+2.78` overall and **gained `+2.98` on `<8s`**, **Candidate B (`linear1x`) training/eval was skipped** to preserve Starter credits for Phase 3.
  - **Total Phase 2 Modal spend:** **`$1.59`** (`$22.91 - $21.32`, under the **`$1.90` cap**), leaving **`$7.09`** in Modal Starter credits for Phase 3.

---

## 1. Part A: Implemented Upgrades (Backward-Compatible & Opt-In)

All Phase 2 additions keep `enable_streaming_architecture=false` and preserve existing configs, checkpoints, and all 84 baseline tests:

| ID | Upgrade | Files Modified | Key Behavior |
|---|---|---|---|
| **A1** | ModernBERT Local Attention Widening | `src/model/backbones.py`, `src/model/configuration_dlm.py`, `src/model/dd_model.py`, `src/model/modeling_dlm.py`, `src/trainer/dd_trainer.py` | Added `modernbert_local_attention: int \| None = None` (`set_local_attention` updates `config.local_attention` and all sliding layers' `attn.sliding_window`; RoPE `sliding_attention.rope_theta=10000.0` preserved; persisted to `config.json` & `model_args.json`). |
| **A2** | Identity-Preserving 2x Audio Bridge | `src/model/modeling_dlm.py`, `src/model/dd_model.py`, `src/utils.py`, `src/trainer/dd_trainer.py`, `scripts/model-manager/eval_vi2en.py` | Added `AudioDownsampleBridge` (`masked_avg_pool_2x` + zero-init residual `Conv1d(k=3,s=2,p=1)->LN->GELU->Linear` + `audio_projector` + zero-init residual `LN->Linear(H,2H)->GELU->Dropout(0.1)->Linear(2H,H)`), single-source-of-truth `project_audio_embeds()`, `strict=False` checkpoint warm-start verification with zero missing core keys, and `audio_lr_multiplier` coverage for `audio_bridge.*`. |
| **A3** | Exact ELBO Loss & Antithetic Timesteps | `src/trainer/dd_trainer.py` | Added `weighting="elbo"` (uniform sample weight + valid masked token normalization without the `13x` endpoint attenuation of `"linear"`) and `antithetic_timesteps=True` (`t2 = (T + 1) - t1` paired views preserving `Uniform{1..T}` marginals). |
| **A4** | Audio Embedding SpecAugment | `src/trainer/dd_trainer.py` | Added train-only post-`repeat(2,1,1)` perturbations on `precomputed_audio_embeds` respecting `precomputed_audio_mask`: `audio_time_mask_prob`, `audio_num_time_masks`, `audio_max_time_mask_ratio`, `audio_channel_dropout`, `audio_noise_std`. |
| **A5** | EMA Shadow Weights | `src/trainer/dd_trainer.py` | Added `use_ema` / `ema_decay` updated strictly on accepted optimizer steps (skipping NaN/Inf-skipped steps) with bias-corrected warmup decay and `try...finally` weight swap during `evaluate()` and `_save()`. |
| **A6** | Multi-Utterance Stitching & Mixing | `src/data/dd_data.py`, `src/data/vi2en_mmbert.py` | Added worker-level Parquet stream mixing (`extra_precomputed_data_dir`, `extra_data_mix_ratio`) and on-the-fly 2–3 utterance stitching (`stitch_prob_2`, `stitch_prob_3`, `stitch_max_audio_frames`, `stitch_pause_min_frames..stitch_pause_max_frames`) with zero-frame pauses, spaced SentencePiece re-tokenization, overflow carry-over, and stream-end flush. |

Unit tests in `test/test_v2_upgrades.py` (6 tests covering A1–A6) and all 84 existing tests pass (`90 passed`).

---

## 2. Part B: Multi-Domain EnviT5 SeqKD Dataset (`/vol/data/multidomain_envit5`)

Built via `modal_app/train_app.py --action build-multidomain-data` (`ap-ute99UxpcwBRtJdEcYWggp`, `1x L40S`, `832.29s`, est. `$0.4601`, billing delta `$0.63`).

### 2.1 HuggingFace Source Probe Results

| Candidate Corpus | Status | Splits / Info Rows | Outcome / Failure Reason |
|---|---|---|---|
| `linhtran92/viet_bud500` | Unavailable | — | Gated dataset (`DatasetNotFoundError`) |
| `AILAB-VNUHCM/vivos` | Unavailable | — | Legacy dataset loading script unsupported (`vivos.py`) |
| `doof-ferb/fpt_fosd` | **Available** | `train` (`25,917` rows) | **Ingested** (`24,881` accepted; exhausted) |
| `doof-ferb/LSVSC` | **Available** | `train` (`45,458`), `validation`, `test` | **Ingested** (`35,119` accepted from `36,511` seen) |
| `thanhnew2001/VietSuperSpeech` | Unavailable | `train` (`60,656`), `validation` | Audio decode returned `None` on sample probe |

### 2.2 Filtering, Deduplication, and Corpus Statistics

- **Strict FLEURS Zero-Leakage Blocklist:** Normalized Vietnamese text blocklist built from `google/fleurs` `validation` + `test` (`496` unique normalized transcripts). **`fleurs_blocklist_hits_dropped = 0`**, **`fleurs_verified_overlap = 0`** across all 60,000 accepted rows.
- **Filter Drops (`fpt_fosd` / `LSVSC` / EnviT5):**
  - `doof-ferb/fpt_fosd`: `duration_range=695`, `syllable_range=206`, `short_vi=9` (`24,881 / 25,917` retained before SeqKD).
  - `doof-ferb/LSVSC`: `duration_range=480`, `syllable_range=11` (`35,119 / 36,511` retained before SeqKD).
  - `VietAI/envit5-translation` (`bs=128`, `bf16`, `num_beams=1`) quality filter: `repeat_4gram=1,027` rows dropped.
- **Saved Output Schema & Splits:** Exact `StreamingVi2EnMmBertDataset` Parquet schema saved to `/vol/data/multidomain_envit5`:
  - **`train`:** `59,000` rows across `29` shards (`shard_*.parquet`)
  - **`dev`:** `1,000` stratified rows (`shard_00000.parquet`)
  - **Durations (`sec`):** min `1.50`, mean `5.46`, p50 `4.92`, p95 `10.69`, max `15.95`
  - **Vietnamese syllables:** mean `20.29`, p50 `17.0`, p95 `44.0`, max `70`
  - **English `mmBERT-small-vien` tokens:** mean `18.39`, p50 `16.0`, p95 `40.0`, max `99`

---

## 3. Part C: 1,000-Step L40S Training & FLEURS `validation` (`n=361`) Evaluation

### 3.1 Candidate A (`bridge2x`) Training Trajectory (`ap-DsqJdzaGfIh27L3LRib0x5`)

Warm-started from `/vol/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-8000` (`70,011,342` trainable params) with `configs/vi2en_mmbert_v2_ab_bridge2x.json` (`bs=32 x ga=8 = 256`, `lr=1e-4`, `audio_lr_multiplier=3.0`, `warmup_steps=100`, cosine decay to `max_steps=1000`, `max_length=192`, `stitch_max_audio_frames=900`, `extra_data_mix_ratio=0.30`):

- **Runtime & Stability:** `train_runtime = 1093.404s` (`0.915 steps/s` incl. compile warmup & mid-run evals; steady-state **~`0.88 s/step`**), container wall-clock **`1145.15s`**, **`nan_skip_count = 0`**.
- **Training Loss:** `2.4296` (step 50) -> `2.0281` (step 150) -> `1.8910` (step 500) -> `1.6694` (step 600) -> `1.9046` overall average (`1.8917` at step 1000).
- **VietSpeech `dev` (`500` samples, EMA active during eval):**
  - Step 500: `eval_loss = 2.6574`, `eval_bleu = 14.2210`, `eval_wer = 0.8074`
  - Step 1000 (save eval): `eval_loss = 2.6726`, **`eval_bleu = 15.1317`**, `eval_wer = 0.7972`
  - Post-train final eval: `eval_loss = 2.6884`, `eval_bleu = 14.9689`, **`eval_wer = 0.7949`**

### 3.2 Controlled FLEURS `validation` (`n=361`) Comparison

All evaluations ran on `1x NVIDIA L40S` with identical decoding settings: `length_mode="oracle"`, `iterations=16`, `strategy="reparam-uncond-deterministic-linear"`, `window_rep_penalty=1.15`, `rep_window_size=8`, `cache_audio_embeds=True`, `batch_size=64`. Candidate B (`linear1x`) was skipped per coordinator budget ruling (`msg_c5b3fadb3a7d`).

#### Unchunked (`chunk_max_sec=0.0`) — Primary Architectural Comparison

| Metric / Bucket | Pilot 10k `ckpt-8000` | Candidate A `bridge2x` (`ckpt-1000`) | Candidate B `linear1x` | Delta (`bridge2x` vs `ckpt-8000`) |
|---|---|---|---|---|
| **Overall BLEU-4 (norm / raw)** | `5.19` / `5.55` | **`7.97`** / **`8.62`** | Skipped | **`+2.78` / `+3.07`** |
| **Overall chrF++** | `25.65` | **`30.33`** | Skipped | **`+4.68`** |
| **3-gram Repeat Rate** | `0.1939` | **`0.1108`** | Skipped | **`-0.0831` (-42.9%)** |
| **Length Ratio** | `0.9017` | **`0.9362`** | Skipped | `+0.0345` |
| **Throughput (`tok/s`)** | `231.7` | **`481.6`** | Skipped | **`2.08x`** |
| `<8s` (`n=70`, mean `6.66s`) | `8.34` (raw `9.09`, chrF++ `32.69`) | **`11.32`** (raw **`12.70`**, chrF++ **`37.27`**) | Skipped | **`+2.98`** (Gate passed) |
| `8-12s` (`n=140`, mean `10.18s`) | `7.10` (raw `6.99`, chrF++ `29.03`) | **`10.60`** (raw **`10.96`**, chrF++ **`33.30`**) | Skipped | **`+3.50`** |
| `12-16s` (`n=96`, mean `13.51s`) | `3.80` (raw `4.60`, chrF++ `24.29`) | **`6.64`** (raw **`7.26`**, chrF++ **`31.44`**) | Skipped | **`+2.84`** |
| `>16s` (`n=55`, mean `20.21s`) | `1.91` (raw `2.39`, chrF++ `18.07`) | **`3.16`** (raw **`3.91`**, chrF++ **`19.81`**) | Skipped | **`+1.26`** |

#### Chunked (`chunk_max_sec=10.0, chunk_min_sec=2.5`) Reference Note

| Metric / Bucket | Pilot 10k `ckpt-8000` | Candidate A `bridge2x` (`ckpt-1000`) | Delta (`bridge2x` vs `ckpt-8000`) |
|---|---|---|---|
| **Overall BLEU-4 (norm / raw)** | `5.59` / `5.38` | **`5.61`** / **`5.67`** | `+0.03` / `+0.28` |
| **Overall chrF++** | `33.38` | **`33.98`** | `+0.60` |
| **Length Ratio** | `1.7427` | `1.8105` | `ref_len` duplicated per chunk under `oracle` |
| **Throughput (`tok/s`)** | `864.6` | **`1690.8`** | **`1.96x`** |
| `<8s` (`n=70`) BLEU-4 | `12.35` (chrF++ `37.47`) | **`12.59`** (chrF++ **`40.27`**) | **`+0.24`** |
| `8-12s` (`n=140`) BLEU-4 | `7.02` | **`7.25`** | `+0.24` |
| `12-16s` (`n=96`) BLEU-4 | `4.48` | `4.40` | `-0.08` |
| `>16s` (`n=55`) BLEU-4 | `3.25` | **`3.29`** | `+0.03` |

> **Diagnosis of Unchunked vs Chunked Oracle Eval:** Because `oracle` length mode supplies the full utterance target length to *every* 10s chunk, chunked inference inflates `length_ratio` to `1.74–1.81` and causes `2.3–2.4x` more 2-gram/3-gram repetitions on `>12s` clips. Crucially, widening ModernBERT local attention (`128 -> 1024`) + `2x` downsampling lets unchunked `bridge2x` attend over up to `40.96s` in every sliding layer, pushing unchunked `12-16s` BLEU-4 from `3.80 -> 6.64` (`+75%` relative) after just 1,000 steps. Furthermore, on `<8s` (unchunked vs `chunk10` on `ckpt-8000`), `bridge2x` unchunked (`11.32`, chrF++ `37.27`, 3-gram rep `0.00`) nearly matches `ckpt-8000` chunked (`12.35`) and beats `ckpt-8000` unchunked by `+2.98`.

### 3.3 Compiled `bs=1` Latency Comparison (`1x NVIDIA L40S`, `val[:50]`)

| Model | Compile Config | p50 (ms) | p95 (ms) | Avg (ms) | RTF |
|---|---|---|---|---|---|
| `Whisper + EnviT5` (Phase 1 baseline) | — | `364.35` | `521.33` | — | — |
| `Pilot 10k ckpt-8000` (Phase 1 baseline) | `torch.compile(default, dynamic=True)` | `167.01` | `178.97` | — | — |
| **`Candidate A bridge2x` (`ckpt-1000`)** | `torch.compile(default, dynamic=True)` | **`128.03`** | **`131.04`** | **`127.96`** | **`0.0108`** |

---

## 4. Modal Spend Breakdown & Phase 3 Budget Projection

### 4.1 Phase 2 Modal Billing Audit (`profile: nguyendangkhoa-dev`, `$30.00/mo` Starter)

| Run / Checkpoint | Modal App ID | GPU | Runtime (`s`) | Est. Compute Cost | Billing Delta (`credits`) |
|---|---|---|---|---|---|
| Pre-Phase 2 baseline | — | — | — | — | `-21.32` (`$8.68` left) |
| Part B: `build-multidomain-data` | `ap-ute99UxpcwBRtJdEcYWggp` | `1x L40S` | `832.29` | `$0.4601` | `+$0.63` (`-21.95`) |
| Part C: `vi2en_v2_ab_bridge2x` (1k steps) | `ap-DsqJdzaGfIh27L3LRib0x5` | `1x L40S` | `1145.15` | `$0.6330` | `+$0.84` (`-22.79`) |
| Part C: `pilot_ckpt8000` FLEURS val eval | `ap-dpZ1Zwm7SqKT0Aw5npMAy4` | `1x L40S` | `73.17` | `$0.0404` | combined below |
| Part C: `ab_bridge2x` FLEURS val eval + `bs=1` | `ap-sy5rVQZ1b9ZYcSBpaRSajd` | `1x L40S` | `83.07` | `$0.0459` | `+$0.12` combined (`-22.91`) |
| **Total Phase 2** | **4 ephemeral apps** | `1x L40S` | **`2133.68s`** | **`$1.1794`** | **`$1.59`** (under **`$1.90` cap**) |
| **Remaining Starter Credits** | — | — | — | — | **`$7.09`** (`$30.00 - $22.91`) |

*(Note: Settled Modal `ephemeral_apps` metered cost increased from `$21.3151` to `$22.9081`, i.e., `+$1.5930` total including container boot, Volume commits, and HF streaming.)*

### 4.2 Phase 3 Recommendations (Under Remaining `$7.09` Credits & `$8.00` Campaign Ceiling)

1. **Selected Architecture:** **`bridge2x`** (`audio_downsample_factor=2`, `audio_projector_type="conv_mlp"`, `modernbert_local_attention=1024`, `weighting="elbo"`, `antithetic_timesteps=True`, `use_ema=True`, SpecAugment, and multi-domain stitching).
2. **Stage 1 — Full Main Training (`5,000`–`6,000` steps on `1x L40S`):**
   - Warm-start from `Pilot 10k checkpoint-8000` (or resume/extend from `bridge2x checkpoint-1000` with fresh cosine schedule).
   - Keep `bs=32 x ga=8` (`effective_bs=256`), `lr=1.5e-4` (with `warmup_steps=200`, `cosine` decay), `audio_lr_multiplier=3.0`, `eval_steps=1000` (saving mid-run eval overhead).
   - **Projected Cost on `1x L40S` (`~0.88 s/step` steady-state, `~$0.80–$0.84` settled credits per 1k steps):**
     - **`5,000` steps (`~4,600s`):** `~$2.54` compute / **`~$3.80–$4.10`** settled credits.
     - **`6,000` steps (`~5,500s`):** `~$3.04` compute / **`~$4.60–$4.90`** settled credits.
3. **Stage 2 — Re-train `SyllableLengthPredictor` (`train_length=true`) + Phase 3 Validation/Test Evals:**
   - Because Phase 2 used `skip_legacy_length_head=true` (`train_length=false`) and `bridge2x` now feeds stitched `2–16s` clips (`50 Hz` raw frames into `project_audio_for_length`), Stage 2 should freeze/fine-tune the `SyllableLengthPredictor` head on mixed + stitched audio embeddings so **unchunked** `predicted`-length inference replaces `chunk10` entirely (`~$0.60–$0.90` credits).
   - Final Phase 3 evaluation sweep (`FLEURS validation` + `FLEURS test` with predicted length & unchunked `iterations=16/24` + latency): `~$0.15–$0.25` credits.
   - **Total Phase 3 Projection (`5,000–6,000` steps + length head + final evals):** **`~$4.60–$6.00`**, safely fitting inside the **`$7.09` remaining Starter credits** and keeping total Phase 2+3 Modal spend within the **`$8.00` campaign ceiling** (`$1.59 + $5.50 = ~$7.09`).
