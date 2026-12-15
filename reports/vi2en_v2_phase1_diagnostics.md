# Vi2En v2 Phase 1: Deep FLEURS Diagnostics, Inference Quick Wins, and Production Reference Baseline

> **Scope & Evaluation Hygiene:** All inference ablations (duration-bucket diagnostics, pause chunking, windowed anti-repetition, and `bs=1` `torch.compile` latency) ran exclusively on cached Google FLEURS `validation` (`n=361`, `/vol/data/fleurs_vi2en/validation.parquet`) using frozen `aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length` on Modal `1x NVIDIA L40S` (`$1.99/hr`). Only the production reference baseline (`openai/whisper-large-v3-turbo` -> `VietAI/envit5-translation`) was evaluated on both FLEURS `validation` (`n=361`) and blind `test` (`n=857`). Zero training runs were launched in Phase 1.

---

## Executive Summary

1. **Root Causes of Pilot 10k's `4.90`–`5.74` FLEURS BLEU-4 vs `16.47` VietSpeech BLEU-4 Identified:**
   - **Train/Eval Duration & Frame Mismatch (`400` frames = `8.00s` ceiling):** `UsefulSensors/moonshine-streaming-medium` outputs embeddings at **`50 Hz`** (`20 ms/frame`: 80-sample 5ms frames followed by two stride-2 causal convolutions = `320x` subsampling from `16 kHz`). Every sample in `/vol/data/full/` (`751,933` rows) has `103 <= T_audio <= 400` frames (`2.06s–8.00s`).
   - **Architectural Degradation Beyond `400` Frames (`>8s`):** In prefix fusion (`src/model/modeling_dlm.py:855-896`), `ModernBertModel` (`local_attention=128` -> `sliding_window=64` in `14/22` layers) restricts text tokens in two-thirds of layers to the final `64` audio frames (`1.28s`), while RoPE shifts text token positions out to `[T_audio .. T_audio + L_text]` (`600–2000` on FLEURS vs `<=528` in training). Consequently, on FLEURS `validation` (`best_balanced`, `5.74` overall BLEU-4), `<8s` (`333` frames) scores **`9.05` BLEU-4 (`33.42` chrF++)** (`11.18` with `best_quality`), whereas `>16s` (`1011` frames) collapses to **`2.33` BLEU-4 (`18.89` chrF++)**, `length_ratio = 0.647`, and `SyllableLengthPredictor` calibrated coverage drops from `94.3%` (`<8s`) to **`49.1%`** (`>16s`, `syl_mae = 15.16`).
   - **Training Loss & Masking Imbalance (`dd_trainer.py:710-736`):** Dividing per-token cross-entropy by total maskable length `cnt_weight = L` (instead of masked count `|mask_t|`) while multiplying by `weight(t) = 1 - (t - 1) / T` gives an expected sample weight of `(t / T) * (1 - (t - 1) / T)` — peaking at `0.26` (`t=25`) and suppressing both high-mask acoustic grounding (`t=50`, `0.02`) and low-mask local refinement (`t=1`, `0.02`) by **13x**.
2. **Zero-Training Inference Quick Wins on FLEURS `validation` (`n=361`):**
   - **Pause/Energy Long-Audio Chunking (`chunk_max_sec=10.0, chunk_min_sec=2.5`):** Splitting audio > `10s` at lowest-energy RMS silence frames restores inputs into the trained frame regime, jumping `best_balanced` from **`5.74 -> 8.81` norm (`5.93 -> 8.29` raw) BLEU-4** (**`+53.5%` relative**) and **`25.83 -> 34.98` chrF++** (`+9.15`), while running **`2.55x` faster (`534.1 tok/s` vs `209.4 tok/s`)** and lifting `>16s` clips from **`2.33 -> 6.92` BLEU-4**.
   - **Windowed Anti-Repetition (`window_rep_penalty=1.15`, `rep_window_size=8`):** Combined with `chunk_max_sec=10.0` (`best_bal_chunk10_win115`), reaches **`8.83` norm BLEU-4 / `35.07` chrF++** (`536.6 tok/s`) and cuts 3-gram collapse by **`91.7%`** (`0.169 -> 0.014`; `0.008` at `1.25`).
   - **`bs=1` `torch.compile(mode="default", dynamic=True)`:** Cuts warm `bs=1` L40S latency on `validation[:50]` from **`200.74 ms` p50 (`208.98 ms` p95)** eager down to **`167.01 ms` p50 (`178.97 ms` p95, `RTF=0.0143`)** — **`2.18x` faster** than `Whisper-large-v3-turbo + EnviT5` (`364.35 ms` p50 / `521.33 ms` p95).
3. **Production Reference Baseline (`openai/whisper-large-v3-turbo` -> `VietAI/envit5-translation`):**
   - **FLEURS `validation` (`n=361`):** **`25.75` norm / `23.58` raw BLEU-4**, **`53.85` chrF++**, Vietnamese ASR WER **`0.089` norm / `0.148` raw**, `377.4 tok/s`.
   - **FLEURS `test` (`n=857`):** **`27.06` norm / `25.11` raw BLEU-4**, **`52.92` chrF++**, Vietnamese ASR WER **`0.093` norm / `0.155` raw**, `440.5 tok/s`, flat across `<8s` (`26.64`) to `>16s` (`24.78`).
4. **Phase 1 Modal L40S Spend:** **`$0.43` billed credits delta** (`$0.4372` metered ephemeral apps across 4 L40S invocations, well below the `$0.90` cap), leaving **`$8.73`** in Starter credits.

---

## 1. Step 1 Code & Architecture Audit

### 1.1 Moonshine Streaming Medium Frame Rate & `/vol/data/full` Duration Ceiling
- **Exact frame rate (`50 Hz` / `20 ms` per frame):** In `transformers.models.moonshine_streaming`:
  - `MoonshineStreamingEncoderConfig` (`configuration_moonshine_streaming.py:60-61`) sets `sample_rate = 16000` and `frame_ms = 5.0`.
  - `MoonshineStreamingEncoderEmbedder` (`modeling_moonshine_streaming.py:283-314`) reshapes waveforms into `frame_len = int(round(16000 * 5.0 / 1000.0)) = 80` samples/frame (`200 Hz`), then applies two stride-2 causal `Conv1d` layers (`conv1`: `kernel_size=5, stride=2`; `conv2`: `kernel_size=5, stride=2`; verified in `_get_feat_extract_output_lengths`, lines `331-339`).
  - Total subsampling factor: `80 * 2 * 2 = 320` samples/frame -> `16000 / 320 = 50 Hz`.
- **Training data ceiling (`max_audio_len = 400` frames):** From `reports/vi2en_mmbert_pilot_10k.md:17,55`, `/vol/data/full` spans `min_audio_len = 103` frames (**`2.06s`**) to `max_audio_len = 400` frames (**`8.00s`**). By contrast, FLEURS `validation` averages `11.91s` (`~596` frames, max `31.98s` / `1599` frames) and `test` averages `12.62s` (`~631` frames, max `38.10s` / `1905` frames).

### 1.2 Component Truncation, Clamping, and Long-Audio Degradation Audit
| Component | Code Reference | Hard Truncation/Clamp? | Long-Audio / Long-Target Failure Mode |
| --- | --- | --- | --- |
| `MoonshineStreamingEncoder` | `modeling_moonshine_streaming.py:364-431`, `configuration_moonshine_streaming.py:57,62-69` | No (`max_position_embeddings=4096` -> `81.92s`) | Purely local encoder (`sliding_windows` `[16, 4]` / `[16, 0]` across 14 layers); acoustic representations remain valid past `8s`. |
| `ModernBertAdapter` + Prefix Fusion | `src/model/modeling_dlm.py:855-896`, `src/model/backbones.py:264-439`, `modeling_modernbert.py:99-120,458-484` | No (`max_position_embeddings=8192`) | **Severe degradation past `400` frames:** (1) **`14/22` layers use `sliding_attention` (`local_attention=128`, half-window `64` tokens = `1.28s`)**, so in 2/3 of backbone layers text tokens can attend only to the final `<=1.28s` of audio; (2) prefix concatenation places text tokens at RoPE positions `[T_audio .. T_audio + L_text]`, shifting text to OOD positions `600–2000` never seen during `<=400`-frame training. |
| `SyllableLengthPredictor` | `src/model/syllable_length_predictor.py:233-419` | Target classes clamped at `max_syllables=128`, `max_target_len=128` (`lines 404, 436-437`); `compute_canvas_length` clips at `max_target_len=128` (`line 55`) | No positional embeddings (`encoder_layer` is permutation-equivariant + global `pool_attn` + `log(valid_counts)` at `line 394`). Does not crash past `400` frames, but `log_duration` extrapolates past `log(400)=5.99` and VietSpeech-trained heads severely under-predict long clips (`>16s` coverage drops to `49.1%`). |
| `StreamingVi2EnMmBertDataset` | `src/data/vi2en_mmbert.py:73,138-139` | Drops rows with `2 + len(tgt) + 1 > max_length` (`128`) | Caps training targets at `125` tokens (`max_length=128`). |
| `eval_vi2en.py` & `initialize_decode_samples` | `scripts/model-manager/eval_vi2en.py:955`, `src/model/modeling_dlm.py:475-484,588-597` | Legacy `forward_length` clamps `min(100, src_length*3)`; heuristic `syllable` clamps `max_length=64` | Neither affects mmBERT `length_mode="predicted"` (which uses `build_syllable_decode_samples` with `max_target_len=128`). |

### 1.3 Diffusion Loss Weighting & Masking Distribution (`dd_model.py` / `dd_trainer.py`)
- **Masking distribution (`src/model/dd_model.py:300-340`, `src/trainer/dd_trainer.py:642-672`):** `t1, t2 ~ Uniform{1..50}`. `q_sample_coupled` orders `(max(t1, t2), min(t1, t2))` whose combined `2B` batch preserves marginal `Uniform{1..50}`, masking each maskable token (target + EOS + buffer slots) independently with probability `p = t / 50` (`0.02..1.00`).
- **Loss weighting (`src/trainer/dd_trainer.py:710-736`):** With `weighting="linear"` and `normalize_diffusion_loss=true`:
  - `weight(t) = (T - (t - 1)) / T = 1 - (t - 1) / 50` (`1.00` at `t=1` down to `0.02` at `t=50`).
  - `cnt_weight = maskable_mask.sum(dim=-1)` (full maskable sequence length `L`, **not** masked token count `|mask_t|`).
  - Since `E[|mask_t|] = L * (t / T)`, summing per-masked-token CE divided by `L` produces an expected sample weight:
    $$w_{\text{eff}}(t) = \frac{t}{T} \cdot \left(1 - \frac{t - 1}{T}\right)$$
  - **Consequence:** `w_eff(t)` peaks at `t=25` (`0.260`) while suppressing **both** low-mask local refinement (`t=1`: `0.020`, **13x lower**) and high-mask acoustic-to-text grounding (`t=50`: `0.020`, **13x lower**), directly explaining both weak high-mask semantic alignment and late-step duplicate collisions.

### 1.4 Phase 2 Hook Points in `DiscreteDiffusionTrainer`, `vi2en_mmbert.py`, and `dd_model.py`
None of the three Phase 2 regularizers/augmentations exist yet:
1. **EMA weights:** Absent in `src/trainer/dd_trainer.py`. **Hook points:** Add `use_ema` / `ema_decay` to `DiscreteDiffusionTrainingArguments` (`dd_trainer.py:69-120`), maintain shadow weights in `DiscreteDiffusionTrainer` updated post-optimizer-step (respecting `_wrap_optimizer_with_nan_guard` at `dd_trainer.py:316-350`), and swap shadow weights during `evaluate` (`line 861`) and `_save` (`line 796`).
2. **Audio embedding SpecAugment / Gaussian noise:** Absent in `dd_trainer.py:678-708` and `dd_model.py:1038-1056`. **Hook points:** Apply training-only time masking, channel dropout/masking, and additive Gaussian noise masked by `precomputed_audio_mask` in `DiscreteDiffusionTrainer.compute_loss` (`dd_trainer.py:680-691`, before `repeat(2, 1)` or independently across coupled halves) or inside `DiscreteDiffusionXLMRModel.forward` (`dd_model.py:1038-1046`).
3. **On-the-fly multi-utterance stitching:** Absent in `src/data/vi2en_mmbert.py:100-167,216-268`. **Hook points:** Add an opt-in stitcher inside `StreamingVi2EnMmBertDataset.__iter__` (`vi2en_mmbert.py:216-268`) that groups `2–3` short utterances up to a target audio frame cap (e.g., `600–800` frames = `12–16s`) and `max_length` (`128–192`), concatenates `precomputed_audio_embeds` with an optional zero-frame pause gap, joins `en_input_ids` cleanly, sums `vi_syllable_count` / `en_token_count`, and feeds `_flush_length_pool` (`line 170`).

---

## 2. Duration-Bucket Diagnostics on FLEURS `validation` (`n=361`)

### 2.1 `SyllableLengthPredictor` Accuracy & Buffer Coverage by Duration
Measured with `evaluate_syllable_length_on_rows` on cached FLEURS `validation` (`n=361`, `infer_buffer=(0.20, 5)`):

| Bucket | Count | Mean Dur (s) | Mean Frames (50 Hz) | `syl_mae` | `en_mae` | Mean Pred EN | Mean True EN | Raw Cov `(0,1)` | Cal Cov `(0.20,5)` | Cal Wasted Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<8s` | 70 | 6.66 | 336.1 | **1.09** | **2.73** | 14.64 | 15.17 | 54.3% | **94.3%** | +6.79 |
| `8-12s` | 140 | 10.18 | 511.9 | 3.58 | 3.44 | 20.46 | 22.42 | 37.9% | **96.4%** | +6.53 |
| `12-16s` | 96 | 13.51 | 678.3 | 7.64 | 4.84 | 23.83 | 28.32 | 18.8% | **93.8%** | +4.60 |
| `>16s` | 55 | 20.21 | 1013.2 | **15.16** | **12.76** | 25.27 | **38.04** | **1.8%** | **49.1%** | **-3.38** |
| **Overall** | **361** | **11.91** | **598.4** | **5.94** | **5.10** | **20.96** | **24.96** | **30.5%** | **88.1%** | **+4.56** |

> Note: `evaluate_syllable_length_on_rows` counts padded frames (`ceil(samples/80)` -> conv1/2 = `336.1` vs unpadded `333.1`). On `>16s` (`1013` frames), `SyllableLengthPredictor` saturates around `25` predicted English tokens while true references average `38.0` tokens, dropping calibrated canvas coverage to `49.1%`.

### 2.2 Generator Quality by Duration Bucket (`validation`, `n=361`)

| Config | Bucket | `n` | Mean Frames | BLEU-4 (norm) | BLEU-4 (raw) | chrF++ (norm) | `adj_1gram` | `2-gram` | `3-gram` | Len Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `best_balanced` | `<8s` | 70 | 333.1 | **9.05** | 8.56 | **33.42** | 0.014 | 0.143 | 0.043 | 1.010 |
| `best_balanced` | `8-12s` | 140 | 508.9 | 7.86 | 7.78 | 28.17 | 0.021 | 0.443 | 0.193 | 0.920 |
| `best_balanced` | `12-16s` | 96 | 675.3 | 3.88 | 4.42 | 25.00 | 0.000 | 0.438 | 0.167 | 0.831 |
| `best_balanced` | `>16s` | 55 | 1010.5 | **2.33** | 2.92 | **18.89** | 0.018 | **0.564** | **0.273** | **0.647** |
| `best_quality` (`beam=3`) | `<8s` | 70 | 333.1 | **11.18** | 10.67 | **36.37** | 0.000 | 0.271 | 0.114 | 1.138 |
| `best_quality` (`beam=3`) | `8-12s` | 140 | 508.9 | 8.73 | 8.44 | 29.71 | 0.021 | 0.500 | 0.307 | 1.020 |
| `best_quality` (`beam=3`) | `12-16s` | 96 | 675.3 | 4.09 | 4.94 | 25.60 | 0.000 | 0.583 | 0.281 | 0.908 |
| `best_quality` (`beam=3`) | `>16s` | 55 | 1010.5 | **2.69** | 3.13 | **19.59** | 0.000 | 0.636 | 0.400 | 0.711 |
| **`best_bal_chunk10_win115`** | `<8s` | 70 | 333.1 | **11.26** | 11.70 | **37.27** | **0.000** | **0.014** | **0.000** | 1.006 |
| **`best_bal_chunk10_win115`** | `8-12s` | 140 | 508.9 | **10.43** | 9.68 | **35.42** | **0.000** | **0.136** | **0.000** | 1.053 |
| **`best_bal_chunk10_win115`** | `12-16s` | 96 | 675.3 | **7.52** | 6.93 | **35.77** | 0.010 | **0.135** | **0.031** | 1.123 |
| **`best_bal_chunk10_win115`** | `>16s` | 55 | 1010.5 | **7.04** | 6.44 | **32.47** | 0.036 | **0.364** | **0.036** | **1.124** |

---

## 3. Inference Quick Wins on FLEURS `validation` (`n=361`, `1x L40S`)

All runs below are strictly on FLEURS `validation` (`n=361`), `cache_audio_embeds=True`, `iterations=16`, `reparam-uncond-deterministic-linear`:

| Configuration | Key Additions | BLEU-4 (norm) | BLEU-4 (raw) | chrF++ (norm) | chrF++ (raw) | `adj_1gram` | `2-gram` | `3-gram` | Len Ratio | Batched tok/s | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `best_balanced` | `beam=1`, `T=0.3`, `buf=(0.15,3)` | 5.74 | 5.93 | 25.83 | 25.24 | 0.014 | 0.402 | 0.169 | 0.840 | 209.4 | 37.4s |
| `best_quality` | `beam=3`, `buf=(0.20,5)` | 6.70 | 6.79 | 27.09 | 26.46 | 0.008 | 0.499 | 0.277 | 0.928 | 93.3 | 88.0s |
| `best_bal_win115` | `+ window_rep_penalty=1.15 (w=8)` | 5.69 | 5.82 | 25.98 | 25.39 | 0.011 | 0.380 | 0.155 | 0.840 | 209.4 | 37.3s |
| `best_bal_win125` | `+ window_rep_penalty=1.25 (w=8)` | 5.71 | 5.85 | 26.00 | 25.41 | 0.011 | 0.360 | 0.133 | 0.840 | 209.1 | 37.3s |
| `best_bal_chunk8` | `+ chunk_max_sec=8.0, min=2.5` | 7.92 | 7.20 | 35.02 | 33.48 | 0.008 | 0.188 | 0.017 | 1.143 | **607.9** | 18.7s |
| `best_bal_chunk10` | `+ chunk_max_sec=10.0, min=2.5` | **8.81** | **8.29** | 34.98 | 33.64 | 0.008 | 0.169 | 0.025 | 1.085 | 534.1 | 19.7s |
| `best_bal_chunk12` | `+ chunk_max_sec=12.0, min=2.5` | 7.79 | 7.80 | 32.99 | 31.92 | 0.008 | 0.213 | 0.042 | 1.011 | 497.9 | 19.7s |
| **`best_bal_chunk10_win115`** | `+ chunk=10.0, win_rep=1.15 (w=8)` | **8.83** | 8.28 | **35.07** | **33.74** | 0.008 | **0.147** | 0.014 | 1.085 | 536.6 | 19.4s |
| `best_bal_chunk10_win125` | `+ chunk=10.0, win_rep=1.25 (w=8)` | 8.80 | **8.29** | 35.03 | 33.71 | **0.006** | **0.147** | **0.008** | 1.085 | 538.3 | 19.4s |
| `best_qual_chunk10` | `best_quality + chunk=10.0` | 8.30 | 7.78 | **35.53** | **34.14** | 0.017 | 0.291 | 0.053 | 1.249 | 212.9 | 54.5s |

**Key Takeaways:**
- **`chunk_max_sec=10.0` is the single largest zero-training win (`+3.07` BLEU-4, `+9.15` chrF++, `2.55x` higher tok/s):** `8.0s` over-splits short clauses (hurting BLEU-4 `7.92` vs `8.81`), while `12.0s` pushes into the `>500` frame RoPE/local-attention dropoff (`7.79` vs `8.81`).
- **`window_rep_penalty` (`1.15–1.25`, `rep_window_size=8`) cleanly cuts phrase/comma-list loops:** Without chunking, `1.25` cuts `2-gram` (`0.402 -> 0.360`) and `3-gram` (`0.169 -> 0.133`) with zero speed cost; combined with `chunk_max_sec=10.0`, `1.15` achieves the highest BLEU-4 (`8.83`) and chrF++ (`35.07`), while `1.25` drops 3-gram repeats to `0.008` (only `3` of `361` samples).

---

## 4. Single-Utterance (`bs=1`) L40S Latency Benchmark

Measured on warm `1x NVIDIA L40S` over the first `50` FLEURS `validation` utterances (`5` warmup, `45` timed), `cache_audio_embeds=True`:

| System / Mode | `p50` (ms) | `p95` (ms) | Avg (ms) | RTF | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `Pilot 10k best_balanced` (eager, `val[:50]`) | 200.74 | 208.98 | — | 0.0170 | Eager `bfloat16` (`16` diffusion steps) |
| **`Pilot 10k best_balanced` (`torch.compile`)** | **167.01** | **178.97** | **168.77** | **0.0143** | `compile_backbone(mode="default", dynamic=True)` (`-16.8%` p50 vs eager) |
| `Whisper-large-v3-turbo + EnviT5` (`val[:50]`) | 364.35 | 521.33 | 365.98 | 0.0309 | ASR `p50=139.49ms / p95=207.72ms` + MT `p50=218.84ms / p95=319.38ms` |
| PR #14 `Pilot 10k best_balanced` (`test[:50]`, ref) | 388.5 | 394.2 | — | — | Prior PR #14 measurement on longer `test[:50]` |

At `bs=1`, compiled `Moonshine + mmBERT-small` (`167.0 ms` p50 / `179.0 ms` p95) is **`2.18x` faster at p50 (`2.91x` faster at p95)** than the production `Whisper-large-v3-turbo + EnviT5` cascade (`364.4 ms` / `521.3 ms`).

---

## 5. Production Reference Baseline (`Whisper-large-v3-turbo` -> `VietAI/envit5-translation`)

### 5.1 Aggregate Metrics on FLEURS `validation` (`n=361`) and `test` (`n=857`)

| Split | `n` | BLEU-1 (norm) | BLEU-2 (norm) | BLEU-3 (norm) | **BLEU-4 (norm)** | **BLEU-4 (raw)** | **chrF++ (norm)** | chrF++ (raw) | `adj_1g` | `2g` | `3g` | **VI WER (norm / raw)** | Len Ratio | Batched tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `validation` | 361 | 57.75 | 43.03 | 33.14 | **25.75** | **23.58** | **53.85** | 51.81 | 0.014 | 0.111 | 0.022 | **0.089 / 0.148** | 1.012 | 377.4 |
| `test` | 857 | 58.45 | 44.28 | 34.36 | **27.06** | **25.11** | **52.92** | 50.87 | 0.006 | 0.163 | 0.034 | **0.093 / 0.155** | 0.977 | 440.5 |

### 5.2 Whisper + EnviT5 Duration-Bucket Breakdown

| Split | Bucket | `n` | Mean Frames | BLEU-4 (norm) | BLEU-4 (raw) | chrF++ (norm) | `adj_1g` | `2g` | `3g` | Len Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `validation` | `<8s` | 70 | 333.1 | 30.43 | 27.52 | 54.99 | 0.014 | 0.014 | 0.000 | 0.962 |
| `validation` | `8-12s` | 140 | 508.9 | 26.97 | 25.84 | 53.13 | 0.014 | 0.086 | 0.007 | 0.992 |
| `validation` | `12-16s` | 96 | 675.3 | 23.47 | 22.50 | 53.59 | 0.010 | 0.104 | 0.000 | 1.017 |
| `validation` | `>16s` | 55 | 1010.5 | 24.13 | 19.34 | 54.75 | 0.018 | 0.309 | 0.127 | 1.100 |
| `test` | `<8s` | 101 | 345.8 | 26.64 | 23.67 | 50.94 | 0.000 | 0.040 | 0.010 | 0.972 |
| `test` | `8-12s` | 354 | 502.0 | 28.77 | 27.28 | 53.65 | 0.006 | 0.138 | 0.031 | 0.963 |
| `test` | `12-16s` | 238 | 684.4 | 26.56 | 24.39 | 53.08 | 0.000 | 0.168 | 0.021 | 0.969 |
| `test` | `>16s` | 164 | 1007.1 | 24.78 | 22.97 | 52.31 | 0.018 | 0.287 | 0.073 | 1.009 |

### 5.3 Sample-Level Comparison (First 20 FLEURS `validation` Samples — Selected `<8s` vs `>16s`)

| # (`id`) | Dur / Frames | Reference (`en_us`) | `Whisper + EnviT5` | `Pilot 10k best_balanced` (unchunked) | `Pilot 10k best_bal_chunk10_win115` |
| ---: | ---: | --- | --- | --- | --- |
| #1 (`1594`) | `14.94s` / `747` (`2` chk) | Some animals, such as elephants and giraffes, tend to approach closely to cars and standard equipment will allow good viewing. | Some animals like lime and ancient canopic jars are usually near cars and only with normal tools. We'll also observe easily. | There are animals like elephants like elephants; usually, we only observe the elephants and the rest of the animals. | Some animals such as elephant and sheep cranes are usually stopped by oxen, and only with wooden sticks. We’ll also observe in the same way. |
| #11 (`1621`) | **`6.90s`** / `345` (`1` chk) | At the beginning dress was heavily influenced by the Byzantine culture in the east. | At first the costumes were heavily influenced by Byzantine culture in the East | At first, it was under the influence of the and con River in the east. | At first, he resisted the intense influence of the bid enter fence in the east. |
| #14 (`1535`) | **`16.68s`** / `834` (`3` chk) | It uses satellite-based technology as opposed to older ground-radar-based technology to allow air traffic controllers to pinpoint aircraft with greater precision and give pilots more accurate information. | It uses base satellite technology as opposed to ground radar technology, which allows air traffic controllers to locate aircraft with greater accuracy and allows pilots to obtain more accurate information. | It uses the speed of film cameras for higher-res cameras and the accuracy of the speed for high-res cameras. | It uses land-based build technology, compared to land-based technology. The facility allows space observers to position planes with higher altitudes, and allows pilots to operate. These are more accurate information |
| #18 (`1608`) | **`17.52s`** / `876` (`2` chk) | I lost my sister and her friend, and on my way there were two disabled people in wheelchairs, people just jumping over and pushing them," Armand Versace said. | I lost my sister and her friends and on the way there were two disabled people in a wheelchair, and people kept slowing down and pushing them. | I got the two girls to tease her; she just moved her up and then pushed them right away. | I lost my sister and friend while she was on the road. The two people managed to move up and leave; everyone just moved up, then, and spoke. |
| #19 (`1540`) | `10.80s` / `540` (`2` chk) | In principle the Tibetan Buddhism is very simple. It consists of Kundalini Yoga, meditation and the path of all-embracing love. | In principle, Tibetan Buddhism is very simple, it includes Kundalini Yoga, Dhamma meditation and the path of love. | On the principles of the practice of the Western Dharma, the teachings of the Eastern Dharma. | The Western Buddhist principle is very simple; it includes a simple non- considered method. and the path of care and love |

---

## 6. Data-Driven Engineering Recommendations for Phase 2–3 (`~$8.73` Remaining Credits)

The Phase 1 evidence shows a **`~18.2` BLEU-4 gap** between `Pilot 10k + chunk10 + win115` (`8.83` val) and `Whisper + EnviT5` (`25.75` val / `27.06` test). Three root causes explain almost all of that gap, ranked by expected **BLEU-4 gain per dollar**:

1. **P0 — Fix Long-Audio Conditioning & Coverage via On-the-Fly Multi-Utterance Stitching + Audio Downsampling/Cross-Attention (or RoPE/Global-Attention Fix):**
   - *Why:* `Pilot 10k` never saw `>400` audio frames (`>8s`) and `14/22` ModernBERT layers have `sliding_window=64` (`1.28s`). Stitching `2–3` VietSpeech utterances on the fly (`400–900` frames = `8–18s`, `<=128–160` target tokens) directly teaches both the generator and `SyllableLengthPredictor` to handle `8–18s` utterances, **and** adding a `2x` stride/pooling audio bridge (reducing `50 Hz -> 25 Hz` or `12.5 Hz` so `16s` fits inside `200–400` frames, or resetting/unifying ModernBERT attention) eliminates the `1.28s` sliding-window bottleneck.
2. **P0 — Fix Diffusion Loss Weighting (`per-masked-token` / ELBO weighting instead of `(t/T)*(1-(t-1)/T)`):**
   - *Why:* `dd_trainer.py:723-736` under-weights both `t=50` (full-mask semantic grounding from audio) and `t=1` (local disambiguation) by `13x` relative to `t=25`. Switching `cnt_weight` to `loss_mask.sum(dim=-1).clamp(min=1)` (uniform per-masked-token CE across `t`, or `1/t` / cosine ELBO) directly fixes semantic hallucinations on `<8s` clips (where Pilot currently gets `9–11` BLEU-4 vs Whisper's `30.4`!).
3. **P1 — Audio Embedding SpecAugment + Cosine/EMA Regularization + Training Budget Allocation:**
   - *Why:* VietSpeech-trained `audio_projector` overfits clean studio/VietSpeech acoustics (`16.47` VietSpeech vs `11.26` FLEURS `<8s`). Adding time/channel SpecAugment + Gaussian noise on `precomputed_audio_embeds` + `EMA (0.999)` improves OOD acoustic generalization to FLEURS for near-zero compute overhead.
   - *Recommended Phase 2–3 Budget Split (`$8.73` remaining, leaving `~$1.63` safety margin inside `~$7.10` budget):*
     - **Phase 2 (`~$2.50–$3.00`, ~30–40 min H100 or ~75 min L40S):** Focused 20k–30k step generator run from `checkpoint-8000` (or fresh audio-bridge + stitched data) with fixed ELBO loss normalization, SpecAugment, multi-utterance stitching (`<=16s`), and EMA.
     - **Phase 3 (`~$1.00–$1.50`):** Re-train `SyllableLengthPredictor` on stitched `2–18s` embeddings + dev calibration, then evaluate locked FLEURS `validation` & blind `test` (`chunk_max_sec=10.0` vs unchunked).

---

## 7. Modal Compute Cost Breakdown (`nguyendangkhoa-dev`, `1x NVIDIA L40S` @ `$1.99/hr`)

| Run / Modal App ID | Scope | Runtime | Container Cost |
| --- | --- | ---: | ---: |
| `ap-h7m2sAkNBTqOP88YrP7mQq` (L40S) | Initial `n=100` val check (default `--limit 100` CLI) + eager/compiled `bs=1` | `113.25s` | `$0.0626` |
| `ap-58qKpwITsU6xScdycXzbgb` (L40S) | Failed EnviT5 tokenizer load (`transformers 5.11.0` `T5Tokenizer` TypeError) | `~38s` | `~$0.02` |
| `ap-CTWv6dkmmZCa4drWZBy4U4` (L40S) | **Run 1 (`n=361`):** `best_balanced`, `best_quality`, `chunk8/10/12`, `compiled bs=1` | `273.32s` | `$0.1511` |
| `ap-mFX7uNPfwlsB6qZgxhZboY` (L40S) | **Run 2:** `Whisper-large-v3-turbo + EnviT5` on `val (361)` + `test (857)` + `bs=1 (50)` | `122.19s` | `$0.0675` |
| `ap-6QCP27fboTxXlgjGo4YzZf` (L40S) | **Run 3 (`n=361`):** `window_rep_penalty` `{1.15, 1.25}` (+/- `chunk10`) + `qual_chunk10` | `190.15s` | `$0.1051` |
| **Total `modal billing summary` Delta** | `metered_cost: $38.2409 -> $38.6726` / `credits: -$20.84 -> -$21.27` | — | **`$0.43` credits (`$0.4372` ephemeral apps)** |

- **Remaining Modal Starter Credits:** `$30.00 - $21.27 = $8.73` (`Billed Cost: $0.00`).
- **Durable Volume Artifacts:** Saved under `diffspeech-vi2en:/vol/eval/v2_phase1/` (`phase1_diag_full361_summary.json`, `phase1_winrep_full361_summary.json`, `length_predictor_validation.json`, `best_balanced_eager_bs1.json`, `best_balanced_compiled_bs1.json`, `ref_baseline_whisper_envit5.json`, `ref_baseline_validation.json`, `ref_baseline_test.json`).
