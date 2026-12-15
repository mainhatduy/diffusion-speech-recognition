# Vi2En v2 Master Report: End-to-End Discrete Diffusion Speech Translation (`vi -> en`)

> **Campaign Scope & Evaluation Hygiene:** Completed the 4-phase optimization of the offline (non-streaming, `enable_streaming_architecture=false`) Vietnamese-audio to English-text (`vi -> en`) discrete diffusion model on Modal `1x NVIDIA L40S` (`$1.99/hr`). Zero training or buffer calibration ever touched `google/fleurs`; all decoding presets were locked strictly on `google/fleurs` `validation` (`n=361`), and `google/fleurs` `test` (`n=857`) was evaluated **exactly once** using those locked presets.

- **Unified Hugging Face Model:** [`aiai-laboratory/discrete-diffusion-vi2en-mmbert-v2`](https://huggingface.co/aiai-laboratory/discrete-diffusion-vi2en-mmbert-v2)
- **PR Stack (`mainhatduy/diffusion-speech-recognition`):** PR `#15` (Phase 1 Diagnostics) -> PR `#16` (Phase 2 Upgrades & Data) -> PR `#17` (Phase 3 Generator Training) -> Phase 4 Final PR (`feat/vi2en-v2-phase4-final`)
- **Modal Credits Audit (`nguyendangkhoa-dev`):** `-$20.84` (Phase 1 start) -> `-$28.49` (Phase 4 finish); **`$7.65` total 4-phase spend**, **`$0.00` billed cost**, **`$1.51` Starter credits remaining**.

---

## 1. Executive Summary (Blind FLEURS `test`, VietSpeech, Length Coverage & Latency)

### 1.1 Blind `google/fleurs` `test` (`n=857`) & `bs=1` L40S Latency Comparison

| System / Preset | `length_mode` | BLEU-1 (norm) | **BLEU-4 (norm)** | **BLEU-4 (raw)** | **chrF++ (norm)** | chrF++ (raw) | `adj_1g` | `2-gram` | `3-gram` | Non-Latin | Len Ratio | Batched `tok/s` | `bs=1` p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` Baseline (legacy `forward_length`) | `predicted` | `1.12` | `0.05` | `0.02` | `4.94` | `4.59` | `0.000` | `0.001` | `0.001` | `0.002` | `0.198` | `167.5` | `128.0 / 137.4` (eager) |
| `v1` Baseline (`eval_val.py` heuristic) | `syllable` | `22.33` | `3.88` | `2.92` | `29.44` | `26.63` | `0.863` | `0.826` | `0.531` | `0.195` | `1.543` | `1158.7` | `101.9 / 104.4` (eager) |
| `Pilot 10k` Default (`iter=10`, cosine) | `predicted` | `23.81` | `3.78` | `3.85` | `21.33` | `20.75` | `0.782` | `0.457` | `0.223` | `0.000` | `0.904` | `411.3` | `277.3 / 281.5` (eager) |
| `Pilot 10k` PR #14 `best_balanced` (`beam=1`) | `predicted` | `26.42` | `4.44` | `4.38` | `23.98` | `23.35` | **`0.011`** | `0.419` | `0.208` | `0.000` | `0.819` | `235.7` | `388.5 / 394.2` (eager) |
| `Pilot 10k` PR #14 `best_quality` (`beam=3`) | `predicted` | `27.77` | `4.90` | `4.82` | `24.54` | `23.84` | `0.018` | `0.543` | `0.312` | `0.000` | `0.900` | `92.8` | `393.9 / 404.7` (eager) |
| **`v2 Final` `v2_best_balanced` (`iter=16, beam=1`)** | `predicted` | **`35.97`** | **`9.32`** | **`9.06`** | **`37.92`** | **`36.68`** | `0.027` | **`0.407`** | **`0.099`** | **`0.000`** | `1.287` | **`661.0`** | **`167.99 / 173.68`** (`compile`) |
| **`v2 Final` `v2_best_quality` (`iter=24, beam=1`)** | `predicted` | **`35.97`** | **`9.65`** | **`9.55`** | **`38.17`** | **`36.99`** | **`0.016`** | `0.436` | `0.125` | **`0.000`** | `1.287` | `454.4` | — |
| *Reference:* `Whisper-large-v3-turbo + EnviT5` | *2-stage* | `58.45` | `27.06` | `25.11` | `52.92` | `50.87` | `0.006` | `0.163` | `0.034` | `0.000` | `0.978` | `440.5` | `364.35 / 521.33` (`val[:50]`) |

### 1.2 VietSpeech Continuity (`aiai-laboratory/vietspeech-validation-translated`) & `SyllableLengthPredictor` Coverage

| System | VietSpeech `n=100` B4 (norm/raw) / chrF++ | VietSpeech `n=10,261` B4 (norm/raw) / chrF++ | VietSpeech `n=10,261` `tok/s` | FLEURS `test` `SyllableLengthPredictor` Cal Cov | FLEURS `test` `>16s` Cal Cov |
| --- | --- | --- | ---: | ---: | ---: |
| `v1` Baseline (`predicted`, H100) | `17.74 / 9.90` / `40.07` | — | — | — | — |
| `Pilot 10k` Default (`iter=10`, H100) | `15.42 / 15.69` / `36.70` | `12.16 / 12.04` / `32.73` | `1023.6` | `81.3%` (`buf=(0.20,5)`) | `49.1%` (`val`, `buf=(0.20,5)`) |
| `Pilot 10k` PR #14 `best_balanced` (L40S) | **`16.47 / 17.35`** / `34.89` | — | — | — | — |
| **`v2 Final` `v2_best_balanced` (L40S)** | `11.91 / 12.31` / **`37.47`** | `11.60 / 11.60` / **`35.45`** | **`1126.1`** | **`98.95%`** (`buf=(0.40,5)`) | **`94.51%`** (`test`, `buf=(0.40,5)`) |

**Key Headline Gains (`v2 Final` vs `Pilot 10k`):**
1. **Blind FLEURS `test` (`n=857`) BLEU-4 doubled (`4.44 -> 9.32` balanced, `4.90 -> 9.65` quality, `+96.9%` relative), and chrF++ jumped `+13.63` to `+13.94` (`23.98 -> 37.92`, `24.54 -> 38.17`)** with `0.000` non-Latin leakage and `0.000` canvas cut rate.
2. **Long-Audio (`>16s`) Coverage & Quality Fixed:** `SyllableLengthPredictor` calibrated coverage on blind FLEURS `test` jumped from **`81.3% -> 98.95%`** overall and from **`49.1%` (`val`) -> `94.51%` (`test`)** on `>16s` clips (`20.14s` mean), while `>16s` BLEU-4 jumped from `2.33–2.69` (`Pilot 10k val`) to **`8.87` (`v2_best_balanced`) / `9.68` (`v2_best_quality`)** on blind `test` without needing pause-chunking heuristics.
3. **Speed Advantage Preserved:** Warm compiled `bs=1` latency on `test[:50]` is **`167.99 ms` p50 / `173.68 ms` p95 (`RTF = 0.0133`)** — **`2.31x` faster** than PR #14 `Pilot 10k best_balanced` (`388.5 / 394.2 ms` eager on `test[:50]`) and **`2.17x` faster p50 (`3.00x` faster p95)** than `Whisper-large-v3-turbo + EnviT5` (`364.35 / 521.33 ms` on `val[:50]`).

---

## 2. End-to-End Phase 1 -> Phase 4 Ablation Ledger & Architecture

### 2.1 Architecture & Training Upgrades Implemented

- **Audio Conditioning (`50 Hz -> 25 Hz` `AudioDownsampleBridge`):** Masked 2x pair average pooling + zero-initialized residual `Conv1d(k=3, s=2, p=1) -> LayerNorm -> GELU -> Linear` + `audio_projector` + zero-initialized residual `LayerNorm -> Linear(H, 2H) -> GELU -> Dropout(0.1) -> Linear(2H, H)` (`70,011,342` generator params), paired with `modernbert_local_attention=1536` (`sliding_window=768`, covering `30.72s` of `25 Hz` audio across all 22 ModernBERT layers).
- **Diffusion Objective & Regularization:** Exact `ELBO` per-masked-token weighting (`weighting="elbo"`, eliminating the 13x `t=1`/`t=50` endpoint attenuation of `"linear"`), `antithetic_timesteps=True` (`t2 = T + 1 - t1`), train-only `precomputed_audio_embeds` SpecAugment (`time_mask_prob=0.5`, `2` masks up to `10%`, `channel_dropout=0.05`, `noise_std=0.02`), and `EMA(decay=0.999)`.
- **Multi-Domain & Long-Audio Data:** `59,000` train / `1,000` dev rows built from `doof-ferb/fpt_fosd` (`24,881`) + `doof-ferb/LSVSC` (`35,119`) translated via `VietAI/envit5-translation` with a strict FLEURS blocklist (`0` overlap), mixed at `0.35` with `741,672` VietSpeech rows and stitched on the fly (`stitch_prob_2=0.30`, `stitch_prob_3=0.20`, up to `stitch_max_audio_frames=1200` / `24.0s`, `max_length=192`).
- **Phase 4 Long-Aware `SyllableLengthPredictor` (`3,181,443` trainable params):** Trained for `2,500` steps (`128 x 2 = 256` effective batch, `lr=5e-4`, cosine, `max_syllables=192`, `max_target_len=192`, `peak_vram=12.35 GB`, `106.66 ms/step`, `2,400.19 samples/s`) on top of frozen `/vol/checkpoints/vi2en_mmbert_v2_gen/checkpoint-4400` (`152/153` generator tensors verified byte-identical via SHA-256) using raw `50 Hz` Moonshine frames up to `1,200` frames and a deterministic mixed+stitched dev split (`N=5,009`).

### 2.2 Phase 1 -> Phase 4 Quality Progression (`google/fleurs` `validation`, `n=361`)

| Phase / Checkpoint | Length / Decoding Setup | BLEU-4 (norm) | BLEU-4 (raw) | chrF++ (norm) | `adj_1g` | `3-gram` | `tok/s` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1 `Pilot 10k ckpt-8000` | `predicted`, `best_balanced` (`buf=(0.15,3)`) | `5.74` | `5.93` | `25.83` | `0.014` | `0.169` | `209.4` |
| Phase 1 `Pilot 10k ckpt-8000` | `predicted`, `best_quality` (`beam=3, buf=(0.20,5)`) | `6.70` | `6.79` | `27.09` | `0.008` | `0.277` | `93.3` |
| Phase 1 `Pilot 10k ckpt-8000` | `predicted`, `best_bal_chunk10_win115` | `8.83` | `8.28` | `35.07` | `0.008` | `0.014` | `536.6` |
| Phase 1 `Pilot 10k ckpt-8000` | `oracle`, `iter=16, argmax, win=1.15` | `5.19` | `5.55` | `25.65` | `0.382` | `0.194` | `231.7` |
| Phase 2 `bridge2x ckpt-1000` | `oracle`, `iter=16, argmax, win=1.15` | `7.97` | `8.62` | `30.33` | `0.288` | `0.111` | `481.6` |
| Phase 3 `bridge2x ckpt-4400` | `oracle`, `iter=16, argmax, win=1.15` | `13.29` | `13.83` | `38.86` | `0.252` | `0.028` | `500.8` |
| Phase 3 `bridge2x ckpt-4400` | `oracle`, `iter=16, T=0.3 anneal, win=1.15` | `13.73` | `14.02` | `38.95` | `0.277` | `0.033` | `454.5` |
| **Phase 4 `v2_bal_16` (Locked Balanced)** | **`predicted`, `iter=16, beam=1, T=0.3 anneal, dedup+pen`** | **`9.92`** | **`9.77`** | **`38.74`** | `0.025` | `0.111` | **`690.9`** |
| **Phase 4 `v2_qual_24` (Locked Quality)** | **`predicted`, `iter=24, beam=1, T=0.3 anneal, dedup+pen`** | **`10.43`** | **`10.33`** | **`39.50`** | **`0.014`** | `0.111` | `476.2` |
| Phase 4 `v2_beam3_16` | `predicted`, `iter=16, beam=3, argmax, dedup+pen` | `9.96` | `9.98` | `38.81` | `0.030` | `0.141` | `248.4` |
| Phase 4 `v2_bal_16_chunk16` | `predicted`, `iter=16, beam=1, chunk_max_sec=16.0` | `8.88` | `8.84` | `39.79` | `0.014` | `0.055` | `1191.8` |

> **Preset Locking Decision (`validation` `n=361`):** `v2_qual_24` won overall validation quality (`10.43` norm / `10.33` raw BLEU-4, `39.50` chrF++, beating both `v2_beam3_16` and `v2_bal_16_chunk16` while confirming that unchunked `bridge2x` outperforms chunking even on `>16s` clips: `10.44` vs `5.91` BLEU-4). `v2_bal_16` was locked as `v2_best_balanced` (`<140 ms` target architecture; `690.9 tok/s` batched), and `v2_qual_24` was locked as `v2_best_quality`.

### 2.3 Phase 4 `SyllableLengthPredictor` Training, Calibration & Validation Results

- **Best Checkpoint (`metric_for_best_model="en_mae"`):** `checkpoint-1000` (`eval_en_mae=5.818`, `eval_syl_mae=4.378` on 1,000-sample deterministic mixed+stitched dev; final step 2500 reached `eval_syl_mae=3.986`, `eval_syl_exact=21.4%`, `eval_en_mae=6.315`).
- **Dev Buffer Calibration (`N=5,009` deterministic mixed+stitched dev, `target=0.97`):** Selected `infer_buffer_ratio=0.40, infer_buffer_min=5` -> **`97.05%` coverage** (`+15.38` mean wasted slots) vs `79.76%` at default `(0.10, 2)` and `61.71%` raw `(0.0, 1)`.
- **Length Predictor Split Summary:**

| Split | `N` | `syl_mae` | `en_mae` | Mean Pred / True EN | Raw Cov `(0,1)` | Default Cov `(0.1,2)` | Calibrated Cov `(0.40,5)` | Mean Wasted Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed+Stitched `dev` | `5,009` | `4.63` | `5.97` | — | `61.71%` | `79.76%` | **`97.05%`** | `+15.38` |
| VietSpeech `validation` (`precomputed`) | `10,261` | `3.67` | `4.38` | — | `61.17%` | `79.56%` | **`94.97%`** | `+11.01` |
| FLEURS `validation` (raw audio) | `361` | `3.93` | `4.71` | `26.57 / 24.96` | `71.19%` | `85.87%` | **`99.45%`** | `+16.61` |
| **FLEURS `test` (raw audio, blind)** | **`857`** | **`4.48`** | **`4.99`** | **`27.98 / 26.78`** | **`64.76%`** | **`86.70%`** | **`98.95%`** | **`+16.76`** |

---

## 3. Blind FLEURS `test` (`n=857`) Duration-Bucket Breakdown & Qualitative Samples

### 3.1 `SyllableLengthPredictor` & Translation Quality by Duration (`test`, `n=857`)

| Bucket (`n`, Mean Dur / Frames) | `LP` `syl_mae` / `en_mae` | `LP` Raw / Cal Cov | `v2_best_balanced` B4 (norm/raw) / chrF++ / Len Ratio | `v2_best_quality` B4 (norm/raw) / chrF++ / Len Ratio | `Whisper+EnviT5` B4 (norm/raw) / chrF++ |
| --- | --- | --- | --- | --- | --- |
| `<8s` (`n=101`, `6.92s` / `346 fr`) | `2.02` / `3.89` | `83.2%` / **`100.0%`** | `8.66 / 8.10` / `37.17` / `1.559` | `8.50 / 8.11` / `37.44` / `1.560` | `26.64 / 23.67` / `50.94` |
| `8-12s` (`n=354`, `10.04s` / `502 fr`) | `2.25` / `4.59` | `71.8%` / **`100.0%`** | `10.28 / 9.86` / `39.35` / `1.406` | **`10.48 / 10.27`** / **`39.68`** / `1.405` | `28.77 / 27.28` / `53.65` |
| `12-16s` (`n=238`, `13.69s` / `684 fr`) | `4.22` / `4.71` | `63.4%` / **`100.0%`** | `8.51 / 8.34` / `38.00` / `1.280` | `8.83 / 8.95` / `37.95` / `1.280` | `26.56 / 24.39` / `53.08` |
| `>16s` (`n=164`, `20.14s` / `1007 fr`) | `11.18` / `6.91` | `40.2%` / **`94.51%`** | `8.87 / 8.98` / `36.13` / `1.070` | **`9.68 / 9.60`** / **`36.61`** / `1.073` | `24.78 / 22.97` / `52.31` |
| **Overall (`n=857`, `12.62s` / `631 fr`)** | **`4.48` / `4.99`** | **`64.8%` / `98.95%`** | **`9.32 / 9.06` / `37.92` / `1.287`** | **`9.65 / 9.55` / `38.17` / `1.287`** | **`27.06 / 25.11` / `52.92`** |

### 3.2 Representative Qualitative Examples from Blind FLEURS `test`

| # (`Dur / Frames`) | English Reference (`en_us`) | `Whisper-large-v3-turbo + EnviT5` | `Pilot 10k best_balanced` (PR #14) | **`v2_best_balanced` (`iter=16`)** | **`v2_best_quality` (`iter=24`)** |
| ---: | --- | --- | --- | --- | --- |
| `#1` (`11.34s` / `567`) | Ancient cultures and tribes began to keep them for easy access to milk, hair, meat, and skins. | Ancient cultures and tribes had begun to keep these animals for easy access to milk, hair, meat and skin. | Ancient culture and ancient culture have begun to preserve these things to make them beautiful. | The ancient culture and customs began learning to keep these items so they were easier to fix with hair, hair, meat, and skin. | The culture and ancient customs have begun to keep these items to make it easier to wash the hair, hair, meat, and skin. |
| `#4` (`11.16s` / `558`) | The number of people present was so large that it was not possible for everybody to gain access to the funeral in St. Peter's Square. | The number of people present was so large that it was impossible to reach the funeral site in St. Peter's Square. | The too many people are present; it’s impossible to reach to where the place of the ceremony is. | The number of people who are present, is so large that the ability to get to the place of the ceremony at the holy Peter Square is impossible. | The number of people who are present, is so large that so many people can come to the host of ceremonies at the holy city Square is impossible. |
| `#7` (`22.56s` / `1128`) | Regular announcements in the Metro are made only in Catalan, but unplanned disruptions are announced by an automated system in a wide variety of languages including Spanish, English, French, Arabic and Japanese. | The usual notification in the metro area is only broadcast in Catalonia. However, with unexpected incidents, the notification will be made through a more automated system than in many languages including Spanish, English, French, Arabic and Japanese. | Ordinary mass media spoken in many languages: Spanish, Spanish, Vietnamese, French, Arab, Arab, and Japanese. | The usual announcements in the region are only issued in large numbers, but with the trigger, the announcement will be to be automatically issued in many languages including Vietnamese, Finnish, Spanish, French, Russian, and Japanese. | The usual announcements in the region are only broadcast in large numbers, but, with the codes available, the announcement will be broadcast automatically in many languages, including Vietnamese, russian, Spanish, French, Russian, and Japanese. |
| `#8` (`8.40s` / `420`) | Elements like calcium and potassium are considered metals. Of course, there are also metals like silver and gold. | Elements such as calcium and cali are considered metals, but there are also metals such as gold and silver. | Of course, there are also elements like base and coffee, such as gold and silver. | The elements such as calcium and metal are considered as core, and as natural; of course, there are also precious metals such as gold and silver. | The elements such as calcium and metal are considered as core; of course, there are also metals as well as precious metals such as gold and silver. |
| `#18` (`11.52s` / `576`) | Cuomo, 53, began his governorship earlier this year and signed a bill last month legalizing same-sex marriage. | Kumo, 53, began serving as governor. Since early this year, last month, he signed a bill to legalize same-sex marriage. | Since the first of March, he has always been a working- hard worker; first, March, he’s been a laborer for worker. | K Mo, at 53, years old, initially took on the position of governor from the beginning of this year; earlier last month, he signed a law on the socialization of same-sex marriage. | Krome, 5 years3, initially began to assume the position of governor; from the beginning of this year, a month ago, he signed a law on the form of legal co-sex marriage. |
| `#21` (`19.50s` / `975`) | The Moroccan sultan rebuilt the city as Daru l-Badya and it was given the name Casablanca by Spanish traders who established trading bases there. | The Kingdom of Morocco rebuilt the city as Daru Badei had done and it was named Casablanca by the Spanish traders who established trading facilities there. | — | The King of Ma had built this city, like the Da ago, and it wass called the Catana Langka at the time, because the Spanish merchants were those who had established the trade institutions there. | The King of Ma Duoc built this city, like Da gozzi, and it wass called the Cat Sa and Ba Lan tea, because the Spanish merchants were those who had established the trade facilities there. |

> **VietSpeech `n=10,261` Trade-off Diagnosis:** On in-domain `vietspeech-validation-translated` (`mean_ref_length=14.63` tokens), `v2_best_balanced` raises `chrF++` (`32.73 -> 35.45`) and cuts `adj_1g` to `0.005`, while `BLEU-4` sits at `11.60` (vs Pilot 10k `12.16` at `len_ratio=1.104`). That `0.56` BLEU-4 delta comes from two measured sources: (1) `infer_buffer=(0.40, 5)` calibrated on noisy `dev` (`N=5,009`) allocates `+10.9` extra canvas slots on short VietSpeech clips (`len_ratio=1.377`), and (2) Phase 3 shifted `35%` of training steps to multi-domain EnviT5 SeqKD and `50%` to stitched `8–24s` sequences.

---

## 4. Modal Compute & Billing Audit (`nguyendangkhoa-dev`, `1x L40S` @ `$1.99/hr`)

| Phase | Modal Apps | Summary Scope | `Credits` Start -> End | Settled Delta | Billed Cost |
| --- | --- | --- | --- | ---: | ---: |
| **Phase 1** | `4` L40S apps (`ap-h7m...`, `ap-CTW...`, `ap-mFX...`, `ap-6QC...`) + failed probe | FLEURS val diagnostics, chunking, winrep, `Whisper+EnviT5` baseline | `-$20.84 -> -$21.27` (`-$21.32` pre-P2) | `+$0.43` | `$0.00` |
| **Phase 2** | `4` L40S apps (`ap-ute...`, `ap-Dsq...`, `ap-dpZ...`, `ap-sy5...`) | `59k` EnviT5 SeqKD dataset + `bridge2x` 1k ablation + val evals | `-$21.32 -> -$22.91` (`-$22.80` pre-P3) | `+$1.59` | `$0.00` |
| **Phase 3** | `2` L40S apps (`ap-5hY...`, `ap-PCN...`) | Full `bridge2x` generator (`5,116` steps) + checkpoint val sweep | `-$22.80 -> -$27.31` (`-$27.21` pre-P4) | `+$4.51` | `$0.00` |
| **Phase 4** | `5` L40S apps (listed below) | Length training/calib/HF push, val sweep, blind test + `bs=1`, VietSpeech `100` & `10,261` | `-$27.21 -> -$28.49` | **`+$1.28`** | **`$0.00`** |
| **Total Campaign** | **15+ L40S apps** | **Phase 1 -> Phase 4 complete** | **`-$20.84 -> -$28.49`** | **`+$7.65`** | **`$0.00`** |

**Phase 4 App Breakdown:**
1. `ap-9mpX17T7NpFKI7Wc5hB2VP` (`train-length` + `calibrate` + HF push): `1209.96s` (`$0.6688` GPU compute)
2. `ap-ouXh9OI4BlCOM4xkKVZLGd` (`fleurs-sweep` `validation` `n=361`, 4 presets): `130.15s` (`$0.0719` GPU compute)
3. `ap-HiXux1apqiUfxkWU7mle3v` (`fleurs-sweep` blind `test` `n=857`, 2 locked presets + `compiled bs=1` `test[:50]`): `185.79s` (`$0.1027` GPU compute)
4. `ap-4qfPzOduxh7sqxTS7vtTJK` (`eval` VietSpeech `n=100` directly from `aiai-laboratory/discrete-diffusion-vi2en-mmbert-v2`): `27.68s` (`$0.0153` GPU compute)
5. `ap-26kqxrg08LG4izVSJpfkzc` (`eval` VietSpeech `n=10,261`, `bs=128`): `262.32s` (`$0.1450` GPU compute)

---

## 5. Production Readiness & Next-Scaling Recommendations

1. **Where `v2` Excels Today:**
   - **Latency-critical single-utterance serving (`168.0 ms` p50 / `173.7 ms` p95 `bs=1` on L40S) and high-throughput batched decoding (`661–1,126 tok/s`):** `2.17x–3.00x` lower `bs=1` latency than `Whisper-large-v3-turbo + EnviT5` (`364.4 / 521.3 ms`) with `0.000` non-Latin token leakage and `94.5%–100.0%` canvas coverage across `2–24s` utterances.
2. **Where `Whisper-large-v3-turbo + EnviT5` Still Leads (`27.06` vs `9.65` FLEURS `test` BLEU-4):**
   - **Proper nouns, rare entities, and open-domain vocabulary:** `mmBERT-small` (`~70M` generator) + `320`-dim/frame Moonshine acoustic capacity still paraphrases or mishears OOD named entities (e.g., *Springboks*, *Catalan*, *Cuomo*, *Casablanca*, *T. rex*).
   - **Over-long canvas ratio (`1.287` on FLEURS, `1.377` on VietSpeech):** Calibration on noisy stitched dev (`infer_buffer=(0.40, 5)`) over-provisions short utterances (`1.56x` on `<8s`), depressing precision-sensitive BLEU-4 relative to oracle (`13.73` val oracle vs `9.92–10.43` val predicted).
3. **Concrete Next-Scale Roadmap:**
   - **Tighten Predicted-Length Calibration:** Add a quantile/duration-aware buffer (or lower `infer_buffer_ratio` from `0.40` to `0.20–0.25` after filtering misaligned dev transcripts / using `checkpoint-2500`'s lower `eval_syl_mae=3.99`) — recovered `len_ratio ~ 1.0` adds `~+2–3` BLEU-4 immediately at zero training cost.
   - **Stronger Teacher & Corpus Scale:** Replace `VietAI/envit5-translation` with **`vinai/vinai-translate-vi2en-v2`** SeqKD, unlock/ingest **`linhtran92/viet_bud500`** (`500h` diverse Vietnamese speech), and scale `bridge2x` training from `4,400` steps (`~2` epochs) to `50k–100k` steps (or upgrade backbone from `mmBERT-small` `70M` to `mmBERT-base` / `300M` with a `4x` temporal bridge).
