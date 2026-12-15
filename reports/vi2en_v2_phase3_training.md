# Phase 3 Report: Full `bridge2x` Generator Training & Multi-Checkpoint Selection (`1x L40S`)

## Executive Summary

- **Winning Phase 3 Generator Checkpoint:** **`/vol/checkpoints/vi2en_mmbert_v2_gen/checkpoint-4400`**
  - Selected jointly on **`google/fleurs` `validation` (`n=361`, oracle length, unchunked)** (`13.29` norm / `13.83` raw BLEU-4, `38.86` chrF++, `500.8 tok/s`) and **VietSpeech `dev`** (`eval_loss = 2.4321`, `eval_bleu = 18.00`, `eval_wer = 0.7644`).
- **End-to-End FLEURS `validation` (`n=361`) Gains (Oracle Length, Unchunked):**
  - **Overall BLEU-4 (norm / raw):** **`5.19 / 5.55`** (`Pilot 10k ckpt-8000`) -> **`7.97 / 8.62`** (`Phase 2 bridge2x ckpt-1000`) -> **`13.29 / 13.83`** (`Phase 3 ckpt-4400`, **`+5.32 / +5.21` over Phase 2**, **`2.56x` over Phase 1**).
  - **With Decoding Polish (`temp=0.3 + annealing` on `ckpt-4400`):** Reaches **`13.73` norm / `14.02` raw BLEU-4**, **`38.95` chrF++** (`454.5 tok/s`); `iterations=24` reaches **`13.55` norm / `14.04` raw BLEU-4**, **`39.14` chrF++** while cutting adjacent 1-gram repetition nearly in half (`0.2521 -> 0.1385`).
  - **Every Duration Bucket Gained Substantially (`Pilot 10k` -> `Phase 2` -> `Phase 3 ckpt-4400` / `T=0.3 anneal`):**
    - `<8s` (`n=70`): `8.34 -> 11.32 ->` **`18.51` (`18.56` with `T=0.3`, raw `19.83` / `19.53`, chrF++ `44.13` / `44.50`)**
    - `8-12s` (`n=140`): `7.10 -> 10.60 ->` **`15.37` (`15.55` with `T=0.3`, chrF++ `40.04`)**
    - `12-16s` (`n=96`): `3.80 -> 6.64 ->` **`10.92` (`11.27` with `T=0.3`, `11.50` with `iter=24`, chrF++ `40.60`)**
    - `>16s` (`n=55`): `1.91 -> 3.16 ->` **`9.76` (`10.95` with `T=0.3`, `5.7x` over Phase 1)**
- **Compiled `bs=1` Latency (`1x NVIDIA L40S`, `torch.compile(mode="default", dynamic=True)`, `val[:50]`):**
  - **`checkpoint-4400` (`winner_temp03_anneal`):** **`130.48 ms` p50 / `133.49 ms` p95** (`avg = 130.34 ms`, `RTF = 0.0110`) — **`2.79x` faster p50 (`3.91x` faster p95)** than `Whisper-large-v3-turbo + EnviT5` (`364.35 ms` / `521.33 ms`) and **`21.9%` faster p50** than `Pilot 10k` (`167.01 ms`).
- **Evaluation Hygiene & Modal Budget:**
  - Zero training on `google/fleurs` and **zero evaluations on `google/fleurs` `test`** in Phase 3.
  - Phase 3 Modal credits moved from **`-$22.80`** to **`-$27.31`** (`+$4.51` settled across 2 L40S apps: `ap-5hYJ23TY5JTSGpdYPmUesB` + `ap-PCNXrBH4GG5hPTKSFX0D7P`), leaving **`$2.69`** in Starter credits (`$30.00/mo`) for Phase 4 (`SyllableLengthPredictor` retraining, HF push, and final blind `test` + VietSpeech evaluations).

---

## 1. Training Configuration & Warm-Start Verification

Configuration: [`configs/vi2en_mmbert_v2_gen.json`](file:///Users/mainhatduy/orca/workspaces/diffusion-speech-recognition/barramundi/configs/vi2en_mmbert_v2_gen.json)

| Parameter | Phase 2 (`vi2en_v2_ab_bridge2x`) | Phase 3 (`vi2en_mmbert_v2_gen`) | Purpose / Notes |
|---|---|---|---|
| `finetune_from_model` | `pilot_10k/checkpoint-8000` | `/vol/checkpoints/vi2en_v2_ab_bridge2x/checkpoint-1000` | Warm-start from winning Phase 2 `bridge2x` checkpoint |
| `modernbert_local_attention` | `1024` (`sliding_window=512`) | **`1536`** (`sliding_window=768`) | Covers up to `30.72s` of `25 Hz` downsampled audio across all 22 layers |
| `audio_downsample_factor` / `projector` | `2` / `conv_mlp` | `2` / `conv_mlp` | `50 Hz -> 25 Hz` `AudioDownsampleBridge` (`enable_streaming_architecture=false`) |
| `extra_precomputed_data_dir` / `mix_ratio` | `/vol/data/multidomain_envit5` / `0.30` | `/vol/data/multidomain_envit5` / **`0.35`** | `59k` multi-domain EnviT5 SeqKD (`fpt_fosd` + `LSVSC`) mixed with `751.9k` VietSpeech |
| `stitch_prob_2` / `stitch_prob_3` | `0.30` / `0.15` | `0.30` / **`0.20`** | Increased 3-utterance stitching frequency |
| `stitch_max_audio_frames` / `max_length` | `900` (`18.0s`) / `192` | **`1200` (`24.0s` raw -> `600` @ `25 Hz`)** / `192` | Covers FLEURS `16–24s` duration tail |
| Batch & Schedule | `32 x 8 = 256`, `lr=1e-4`, `audio_mult=3.0`, `max_steps=1000` | **`32 x 8 = 256`**, `lr=1.2e-4`, `audio_mult=2.0`, `warmup=200`, `cosine`, `max_steps=5500` | Fit in 48 GB L40S VRAM with zero OOM; `--no-push-best` |
| Regularization & Objective | `elbo`, antithetic `t`, SpecAugment, `EMA(0.999)` | `elbo`, antithetic `t`, SpecAugment, `EMA(0.999)` | Identical objective & regularizers |

**Warm-Start Log Verification (`ap-5hYJ23TY5JTSGpdYPmUesB`):**
- `[load_ckpt] Loaded '/vol/checkpoints/vi2en_v2_ab_bridge2x/checkpoint-1000' (strict=False): missing_keys=0, unexpected_keys=0`
- `[vi2en_mmbert_v2_gen] Model ready: total_params=70,011,342, trainable_params=70,011,342, audio_encoder_loaded=False, load_audio_encoder=False, skip_legacy_length_head=True`

---

## 2. Phase 3 Training Trajectory & VietSpeech `dev` Evaluation

Launched on Modal `1x NVIDIA L40S` (`ap-5hYJ23TY5JTSGpdYPmUesB`, `--max-runtime-hours 1.65`, `--no-push-best`). The runtime guardrail triggered cleanly at **`step 5116 / 5500`** (`93.0%` of the cosine schedule, `lr=1.69e-6`), saving `checkpoint-5116` and running final VietSpeech `dev` evaluation.

- **Throughput & Stability:** `train_runtime = 5934.31s`, `train_steps_per_second = 0.927`, `train_samples_per_second = 237.264`, overall `train_loss = 1.6400`, **`nan_skip_count = 0`**.
- **Saved Volume Checkpoints (`/vol/checkpoints/vi2en_mmbert_v2_gen/`):** `checkpoint-1100`, `checkpoint-2200`, `checkpoint-3300`, `checkpoint-4400`, `checkpoint-5116`.

| Step | Elapsed (`s`) | Train Loss | Grad Norm | Learning Rate | VietSpeech `dev` `eval_loss` | VietSpeech `dev` `eval_bleu` | VietSpeech `dev` `eval_wer` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `100` | `285.55` | `1.7972` | `3.5247` | `5.94e-5` | — | — | — |
| `500` | `679.37` | `1.8281` | `4.0663` | `1.19e-4` | — | — | — |
| `1100` | `1335.97` | `1.8285` | `3.9418` | `1.12e-4` | `2.7184` | `15.42` | `0.7959` |
| `1600` | `1960.19` | `1.7399` | `3.3734` | `1.01e-4` | — | — | — |
| `2200` | `2751.27` | `1.8637` | `3.7349` | `8.26e-5` | `2.5676` | `16.89` | `0.7796` |
| `2700` | `3425.46` | `1.5927` | `3.2683` | `6.54e-5` | — | — | — |
| `3300` | `4032.27` | `1.4068` | `3.2158` | `4.42e-5` | `2.5434` | `17.55` | `0.7722` |
| `3800` | `4551.11` | `1.4160` | `3.2714` | `2.80e-5` | — | — | — |
| `4400` | `5175.07` | `1.5977` | `3.4974` | `1.23e-5` | **`2.4321`** | `18.00` | `0.7644` |
| `4800` | `5608.44` | `1.6568` | `3.7698` | `5.11e-6` | — | — | — |
| `5000` | `5818.61` | `1.4179` | `3.2822` | `2.63e-6` | — | — | — |
| `5116` | `5992.84` | `1.4448` (`5100`) / `1.6400` avg | `3.2145` (`5100`) | `1.69e-6` | `2.4722` | **`18.58`** | **`0.7607`** |

---

## 3. FLEURS `validation` (`n=361`) Multi-Checkpoint Progression & Decoding Polish

Evaluated in a single consolidated `1x L40S` container (`ap-PCNXrBH4GG5hPTKSFX0D7P`, `180.5s`, `$0.0998` compute) strictly on cached `google/fleurs` `validation` (`n=361`), `length_mode="oracle"`, `chunk_max_sec=0.0`, `strategy="reparam-uncond-deterministic-linear"`, `window_rep_penalty=1.15`, `rep_window_size=8`, `cache_audio_embeds=True`, `batch_size=64`. Per coordinator budget ruling (`msg_a63a11093bde`, Option B), `checkpoint-3300`, `checkpoint-4400`, and `checkpoint-5116` were evaluated (skipping `1100` and `2200`).

### 3.1 Overall Progression Table (`Pilot 10k` -> `Phase 2` -> `Phase 3`)

| Model / Checkpoint | Decoding Config | BLEU-4 (norm) | BLEU-4 (raw) | chrF++ (norm / raw) | `adj_1g` | `2-gram` | `3-gram` | Len Ratio | `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pilot 10k ckpt-8000` (Phase 1) | `iter=16, argmax=T, win=1.15` | `5.19` | `5.55` | `25.65` / — | `0.3823` | `0.3850` | `0.1939` | `0.9017` | `231.7` |
| `Phase 2 bridge2x ckpt-1000` | `iter=16, argmax=T, win=1.15` | `7.97` | `8.62` | `30.33` / — | `0.2881` | `0.2770` | `0.1108` | `0.9362` | `481.6` |
| `Phase 3 ckpt-3300` | `iter=16, argmax=T, win=1.15` | `12.55` | `12.84` | `38.34` / `37.43` | `0.3019` | `0.1801` | `0.0305` | `0.9689` | `498.9` |
| **`Phase 3 ckpt-4400` (Winner)** | `iter=16, argmax=T, win=1.15` | **`13.29`** | **`13.83`** | **`38.86`** / **`38.10`** | `0.2521` | `0.1911` | **`0.0277`** | **`0.9723`** | **`500.8`** |
| `Phase 3 ckpt-5116` | `iter=16, argmax=T, win=1.15` | `13.21` | `13.51` | `38.76` / `37.95` | `0.2770` | **`0.1524`** | `0.0305` | `0.9721` | `500.0` |
| `ckpt-4400` (`winner_iter24`) | `iter=24, argmax=T, win=1.15` | `13.55` | **`14.04`** | **`39.14`** / **`38.38`** | **`0.1385`** | `0.2022` | `0.0388` | `0.9710` | `342.7` |
| **`ckpt-4400` (`winner_temp03_anneal`)** | `iter=16, T=0.3+anneal, win=1.15` | **`13.73`** | `14.02` | `38.95` / `38.15` | `0.2770` | `0.1773` | `0.0332` | **`0.9731`** | `454.5` |
| *Reference:* `Whisper + EnviT5` | *2-stage cascade (`val`)* | *25.75* | *23.58* | *53.85 / 51.81* | *0.014* | *0.111* | *0.022* | *1.012* | *377.4* |

### 3.2 Duration-Bucket Breakdown (`google/fleurs` `validation`, `n=361`)

| Model / Checkpoint | `<8s` (`n=70`) B4 (norm/raw) / chrF++ | `8-12s` (`n=140`) B4 (norm/raw) / chrF++ | `12-16s` (`n=96`) B4 (norm/raw) / chrF++ | `>16s` (`n=55`) B4 (norm/raw) / chrF++ |
|---|---|---|---|---|
| `Pilot 10k ckpt-8000` | `8.34 / 9.09` / `32.69` | `7.10 / 6.99` / `29.03` | `3.80 / 4.60` / `24.29` | `1.91 / 2.39` / `18.07` |
| `Phase 2 bridge2x ckpt-1000` | `11.32 / 12.70` / `37.27` | `10.60 / 10.96` / `33.30` | `6.64 / 7.26` / `31.44` | `3.16 / 3.91` / `19.81` |
| `Phase 3 ckpt-3300` | **`18.95`** / `19.18` / `43.69` | `13.86 / 14.03` / `39.52` | `10.18 / 10.98` / `39.37` | `9.54 / 9.58` / `32.24` |
| **`Phase 3 ckpt-4400`** | `18.51` / **`19.83`** / `44.13` | `15.37 / 15.54` / `40.04` | `10.92 / 11.63` / `39.90` | `9.76 / 10.11` / `32.79` |
| `Phase 3 ckpt-5116` | `18.19 / 18.50` / `43.37` | `15.26 / 15.04` / `40.12` | `10.38 / 11.07` / `39.52` | `10.52` / **`11.09`** / `33.11` |
| `ckpt-4400` (`winner_iter24`) | `17.23 / 18.41` / `43.46` | `15.54` / **`15.86`** / **`40.15`** | **`11.50` / `12.37` / `40.60`** | `10.43 / 10.44` / **`33.27`** |
| **`ckpt-4400` (`winner_temp03_anneal`)** | `18.56 / 19.53` / **`44.50`** | **`15.55`** / `15.66` / `39.90` | `11.27 / 11.82` / `40.14` | **`10.95`** / `10.75` / `32.89` |

### 3.3 Compiled `bs=1` Latency (`1x NVIDIA L40S`, `val[:50]`)

| System | Mode / Settings | `p50` (ms) | `p95` (ms) | Avg (ms) | RTF |
|---|---|---:|---:|---:|---:|
| `Whisper-large-v3-turbo + EnviT5` | 2-stage cascade (`val[:50]`) | `364.35` | `521.33` | `365.98` | `0.0309` |
| `Pilot 10k ckpt-8000` | `torch.compile(default, dynamic=True)` | `167.01` | `178.97` | `168.77` | `0.0143` |
| `Phase 2 bridge2x ckpt-1000` | `torch.compile(default, dynamic=True)` | **`128.03`** | **`131.04`** | **`127.96`** | **`0.0108`** |
| **`Phase 3 ckpt-4400` (`winner_temp03_anneal`)** | `torch.compile(default, dynamic=True)`, `T=0.3+anneal` | `130.48` | `133.49` | `130.34` | `0.0110` |

---

## 4. Qualitative Side-by-Side Comparison (`google/fleurs` `validation`)

| Sample (`id`) | Bucket (`Dur`) | Reference (`en_us`) | `Whisper + EnviT5` | `Pilot 10k ckpt-8000` (unchunked) | `Phase 2 bridge2x ckpt-1000` | **`Phase 3 ckpt-4400` (`T=0.3 anneal`)** |
|---|---|---|---|---|---|---|
| `#11` (`1621`) | `<8s` (`6.90s`) | At the beginning dress was heavily influenced by the Byzantine culture in the east. | At first the costumes were heavily influenced by Byzantine culture in the East | At first, the most dominant influence of change was in the east. | Initially, in the case of, the depression was located in the east. | Initially, the enduring influence of the the Byzantine Empire in the East. |
| `#20` (`1566`) | `8-12s` (`9.36s`) | Yet eighty percent of our goods were taxed through tariffs in Central American countries. we treat you. | Eighty percent of our goods are traded through export and import. In Central American countries, we treat you. | Eighty percent of our goods are affected by imported income in the United States and other countries. | Eighty percent of our goods are exported or imported from the countries we are referring to you. | Eighty percent of our goods are taxed through import rates in American countries; we treat you. |
| `#1` (`1594`) | `12-16s` (`14.94s`) | Some animals, such as elephants and giraffes, tend to approach closely to cars and standard equipment will allow good viewing. | Some animals like lime and ancient canopic jars are usually near cars and only with normal tools. We'll also observe easily. | There are some animals like elephants and cranes;; we’ll just observe them by riding or or by watch. | Some animals like humans and sheep, usually, or in other ways, we we'll observe them with common sense. | Some animals like elephants and bears are often often in cars, and with ordinary tools, we can observe it that way. |
| `#14` (`1535`) | `>16s` (`16.68s`) | It uses satellite-based technology as opposed to older ground-radar-based technology to allow air traffic controllers to pinpoint aircraft with greater precision and give pilots more accurate information. | It uses base satellite technology as opposed to ground radar technology, which allows air traffic controllers to locate aircraft with greater accuracy and allows pilots to obtain more accurate information. | It uses higher-high-risk cameras and higher-risk cameras; it’s better to use high-risk cameras and up-to-head cameras. | It uses the technology technology of the, the,, the high of accuracy, and the public' the ability to access the information. | It is used in the technology of ground reconnaissance, in the ground radar, in the to identify planes with higher accuracy and allow aircraft to provide more accurate information. |
| `#18` (`1608`) | `>16s` (`17.52s`) | I lost my sister and her friend, and on my way there were two disabled people in wheelchairs, people just jumping over and pushing them," Armand Versace said. | I lost my sister and her friends and on the way there were two disabled people in a wheelchair, and people kept slowing down and pushing them. | I’m two older sisters; I’ve been separated. So,, everyone, I’ll just move and leave them, the other sisters. | I lost my sister and friends. Everyone just slowed down and and pushed them away. The's a's' on the road. | I lost my sister and her friend, and when they were on duty,, everyone stopped up and pushed them away. A, and a voice. |

**Observation for Phase 4:** 3-gram collapse dropped from `0.1939` (`Pilot 10k`) -> `0.1108` (`Phase 2`) -> **`0.0277`** (`Phase 3 ckpt-4400`), while semantic grounding on `12–24s` utterances improved dramatically (e.g. recovering *Byzantine Empire*, *ground radar*, *identify planes with higher accuracy*, *I lost my sister and her friend*). Remaining local collisions are predominantly single-word adjacent repeats (`the the`, `often often`), which `iterations=24` already cuts by `45%` (`0.2521 -> 0.1385`) and which `dedup_adjacent=True` / `adjacent_rep_penalty` can suppress in Phase 4 decoding.

---

## 5. Modal Spend Audit & Remaining Starter Credits (`nguyendangkhoa-dev`)

| Stage / Run | Modal App ID | GPU | Runtime (`s`) | Est. Compute USD | Billing `credits` | Settled Delta |
|---|---|---|---:|---:|---:|---:|
| Pre-Phase 3 baseline | — | — | — | — | `-$22.80` | — |
| Step 2: Phase 3 training (`5116` steps) | `ap-5hYJ23TY5JTSGpdYPmUesB` | `1x L40S` | `5995.13` | `$3.3140` | `-$27.18` | `+$4.38` |
| Step 3: Consolidated FLEURS `val` sweep (`5` runs + `bs=1`) | `ap-PCNXrBH4GG5hPTKSFX0D7P` | `1x L40S` | `180.50` | `$0.0998` | `-$27.31` | `+$0.13` |
| **Total Phase 3** | **2 ephemeral apps** | `1x L40S` | **`6175.63`** | **`$3.4138`** | **`-$27.31`** | **`+$4.51`** |
| **Remaining Starter Credits** (`$30.00/mo`) | — | — | — | — | — | **`$2.69`** |

---

## 6. Phase 4 Handoff (`SyllableLengthPredictor` & Final Evaluation)

1. **Selected Generator Checkpoint (`winner_checkpoint`):**
   ```text
   /vol/checkpoints/vi2en_mmbert_v2_gen/checkpoint-4400
   ```
2. **Recommended `SyllableLengthPredictor` Retraining (`train-length` on `1x L40S`):**
   - Warm-start / attach to `/vol/checkpoints/vi2en_mmbert_v2_gen/checkpoint-4400` (`--finetune-from-model /vol/checkpoints/vi2en_mmbert_v2_gen/checkpoint-4400`) with `train_length=true` and frozen generator backbone.
   - Feed **raw `50 Hz` audio embeddings** into `project_audio_for_length` using **stitched + multi-domain data** (`extra_precomputed_data_dir="/vol/data/multidomain_envit5"`, `extra_data_mix_ratio=0.35`, `stitch_prob_2=0.30`, `stitch_prob_3=0.20`, `stitch_max_audio_frames=1200`, `max_length=192`) so `SyllableLengthPredictor` calibrates accurately up to `24s+` (`>16s` clips) and eliminates the need for `chunk10` splitting.
   - Calibrate buffer (`calibrate-length`) on VietSpeech `dev` / stitched `dev` (never `google/fleurs`), then run final unified HF Hub push and blind `google/fleurs` `test` (`n=857`) + VietSpeech evaluations (with `temperature=0.3 + annealing`, `iterations=16/24`, `window_rep_penalty=1.15`, and optional `dedup_adjacent=True`) within the remaining **`$2.69`** Starter credits.
