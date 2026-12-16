# vi-to-en Evaluation Report (mmBERT-small vs v1 Baseline)

Evaluation report for offline Vietnamese-to-English (`vi -> en`) discrete diffusion speech translation models on `aiai-laboratory/vietspeech-validation-translated`.

## Comparison Table (100-Sample Validation Benchmark)

| Metric | v1 (predicted) | Pilot 10k before fix (`[BOS, <vi_en>]`) | Pilot 10k after fix (`[<vi_en>, BOS]`) | New Model (predicted) |
| --- | ---: | ---: | ---: | ---: |
| BLEU-1 (norm) | 38.02 | 34.81 | **40.17** (`+5.36`) | **38.54** |
| BLEU-2 (norm) | 28.83 | 24.43 | **28.40** (`+3.97`) | **27.47** |
| BLEU-3 (norm) | 22.51 | 17.43 | **21.18** (`+3.75`) | **20.47** |
| BLEU-4 (norm) | 17.74 | 12.83 | **16.24** (`+3.41`) | **15.42** |
| BLEU-1 (raw) | 28.67 | 38.51 | **42.37** (`+3.86`) | **39.44** |
| BLEU-2 (raw) | 19.85 | 26.25 | **29.13** (`+2.88`) | **27.58** |
| BLEU-3 (raw) | 13.99 | 18.75 | **21.61** (`+2.86`) | **20.62** |
| BLEU-4 (raw) | 9.90 | 13.75 | **16.48** (`+2.73`) | **15.69** |
| chrF++ (norm) | 40.07 | 32.01 | **35.79** (`+3.78`) | **36.70** |
| chrF++ (raw) | 33.17 | 31.92 | **35.20** (`+3.28`) | **35.94** |
| Avg time / sample (s) | 0.097s | 0.045s | **0.042s** | **0.024s** (`0.0238s`) |
| RTF | 0.0238 | 0.0110 | **0.0103** | **0.0058** |
| Speed (tok/s) | 162.7 | 302.9 | **330.9** | **669.2** |
| Mean pred length (tok) | 15.81 | 13.56 | **13.87** | **15.93** |
| Mean ref length (tok) | N/A | 14.24 | **14.24** | **14.24** |
| Length ratio (pred/ref) | N/A | 0.952 | **0.974** | **1.119** |
| Canvas cut rate | N/A | 0.000 | **0.000** | **0.000** |
| 3-gram repeat rate | 0.110 | 0.000 | **0.010** | **0.000** |
| Non-Latin char rate | 0.060 | 0.000 | **0.000** | **0.000** |

> Note: `mmBERT-small pilot 10k (oracle)` comes from [`aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot`](https://huggingface.co/aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot) (`checkpoint-8000`) evaluated with oracle target length on `1x H100 80GB`. The prior run (`[BOS, <vi_en>]`) used the legacy XLM-R prefix order in `scripts/model-manager/eval_vi2en.py`, which shifted slots `0–1` relative to `StreamingVi2EnMmBertDataset` (`[<vi_en>, BOS]`) and caused 1–3 leading tokens to be dropped. Fixing prefix resolution via `resolve_prefix_tokens()` restores full leading-token alignment (`BLEU-4` norm `12.83 -> 16.24` on 100 samples, `11.56 -> 14.23` on all `10,261` samples, matching `dd_trainer.py`'s `14.2749`). `New Model (predicted)` evaluates [`aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length`](https://huggingface.co/aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length) (frozen `checkpoint-8000` generator + `3.11M`-param `SyllableLengthPredictor`, dev-calibrated buffer `infer_buffer_ratio=0.20, infer_buffer_min=5`, `length_beam=1`) end-to-end from raw audio on `1x H100 80GB` (`$0.0390` on `n=100`, app `ap-7OAOym2dAL3CbekmOjfbJH`; `$0.2753` on `n=10,261`, app `ap-WPhrDDeH1iOraYrXu1LJqh`). See [`reports/vi2en_mmbert_pilot_10k.md`](vi2en_mmbert_pilot_10k.md) for the length-stage training curve, dev calibration, `n=10,261` comparison, and Modal cost breakdown.
>
> **FLEURS Decoding Optimization Update:** For the clean `google/fleurs` (`vi -> en`) benchmark (`validation` `n=361`, blind `test` `n=857`) and discrete-diffusion decoding ablations on `1x L40S`, see [`reports/vi2en_fleurs_decoding_benchmark.md`](vi2en_fleurs_decoding_benchmark.md). Using `best_balanced` (`16` linear steps, `dedup_adjacent`, soft repetition penalties, `T=0.3` annealed, `buf=(0.15,3)`) improves the legacy `n=100` predicted-length benchmark above to **`16.47` norm / `17.35` raw BLEU-4** (`0.000` adjacent repeats, `774.5 tok/s` on L40S) and cuts FLEURS `test` adjacent duplicates by **`98.6%`** (`0.782 -> 0.011`; `best_quality` with `beam=3` reaches `4.90` norm / `4.82` raw BLEU-4 vs `v1` heuristic `3.88 / 2.92`).
>
> **v2 Final Milestone (`bridge2x` + Multi-Domain + `2–24s` Stitched `SyllableLengthPredictor`):** See [`reports/vi2en_v2_final_report.md`](vi2en_v2_final_report.md) and [`aiai-laboratory/discrete-diffusion-vi2en-mmbert-v2`](https://huggingface.co/aiai-laboratory/discrete-diffusion-vi2en-mmbert-v2).

## v2 Milestone Summary (`v1` -> `Pilot 10k` -> `v2 Final`)

| Model / Preset | Blind FLEURS `test` (`n=857`) B4 (norm / raw) | Blind FLEURS `test` chrF++ (norm) | FLEURS `test` Len Cov | VietSpeech `n=10,261` B4 / chrF++ | `bs=1` L40S p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v1` Baseline (`syllable` heuristic) | `3.88 / 2.92` | `29.44` | — | — | `101.9 / 104.4` (eager) |
| `Pilot 10k` PR #14 `best_balanced` (`beam=1`) | `4.44 / 4.38` | `23.98` | `81.3%` (`buf=(0.20,5)`) | `12.16 / 32.73` (`iter=10`) | `388.5 / 394.2` (eager) |
| `Pilot 10k` PR #14 `best_quality` (`beam=3`) | `4.90 / 4.82` | `24.54` | `81.3%` (`buf=(0.20,5)`) | — | `393.9 / 404.7` (eager) |
| **`v2 Final` `v2_best_balanced` (`iter=16, beam=1`)** | **`9.32 / 9.06`** | **`37.92`** | **`98.95%`** (`buf=(0.40,5)`) | `11.60 /` **`35.45`** | **`167.99 / 173.68`** (`compile`) |
| **`v2 Final` `v2_best_quality` (`iter=24, beam=1`)** | **`9.65 / 9.55`** | **`38.17`** | **`98.95%`** (`buf=(0.40,5)`) | — | — |

## Metric Definitions

- **BLEU-1..4 (norm)**: Corpus sacreBLEU (`tokenize="13a"`) computed on NFKC-normalized, lowercased, punctuation-stripped text.
- **BLEU-1..4 (raw)**: Corpus sacreBLEU (`tokenize="13a"`) computed on original casing and punctuation.
- **chrF++ (norm / raw)**: Corpus sacreBLEU `CHRF(word_order=2)` on normalized and original text.
- **Avg time / sample (s)**: Mean wall-clock inference time per sample measured after warm-up (with `torch.cuda.synchronize()` on CUDA).
- **RTF**: Real-time factor (`total_inference_time / total_audio_duration`).
- **Speed (tok/s)**: Generated tokens per second during timed inference.
- **Mean pred / ref length (tok)**: Mean token counts for predictions and references; legacy JSON files without stored reference token lengths show `N/A`.
- **Length ratio (pred/ref)**: `mean_pred_length / mean_ref_length`.
- **Canvas cut rate**: Fraction of outputs whose last active canvas slot is neither EOS nor PAD (indicates a too-short canvas).
- **3-gram repeat rate**: Fraction of outputs containing at least one repeated whitespace-delimited 3-gram.
- **Non-Latin char rate**: Fraction of English outputs containing any non-Latin alphabetic character (e.g., CJK, Hangul, Cyrillic).

## Qualitative Samples (First 20)

| # | Reference | v1 (predicted) | Pilot 10k before fix (`[BOS, <vi_en>]`) | Pilot 10k after fix (`[<vi_en>, BOS]`, oracle) | New Model (predicted) |
| ---: | --- | --- | --- | --- | --- |
| 1 | Mir Tobacco Company, 1929 | the company of the tobaccos is one thousand nine hundred twenty nine | Imperial Company, 1929 | May miracle tobacco company, ’29 | The tobacco company,, etc., home, 1929. |
| 2 | They may try to exert more control over their environment or circumstances. | they can try to gain more control over their environment or their circumstances | to gain more control over their own environment or or circumstances. | Try to exert more control control over their environment or circumstances. | Please try to exert more control over the environment or their own people’s circumstances. |
| 3 | If the kids want to eat anything, let them eat it. | some victims wounded and missings reported that | media and injured people were sent sent to report to them. | There was a wounded messenger and someone to report to Hue. | There was a messenger who got injured and was about to report to Hue. |
| 4 | Therefore, divide the feng land into five parts. | therefore divide the soil into five parts | , they divided the land into five plots. | Therefore, divide the land land into five. | Therefore, divide the land of Phong into five parts. |
| 5 | They consider me a future friend; after that, I got another pen name: Ant. | so that they can be like their true friends in the future i vell added a more title na na little ants in the future | them to be friends in the future. How can I make a piece a piece? | So they can compare in the future future. How can I create a sword sign? | So they can be friends in the future future; how can I write a character “ search Cong”? |
| 6 | Continue eating and watch as the heavy drinkers compete in drinking contests. | continue to enjoy meals and watch the high ranking seniors compete against each other | and and watch the tall players compete up to with each other. | Continue dancing and and watch the tall players compete against each other. | Continue the dance and and watch the the tall- compete compete to the fights with each other. |
| 7 | I wonder if there’s anything wrong with the junior manager. | i wonder what the former manager is doing | , there’s no problem with anything running the business. | I have no idea what’s wrong with the manager. | I have no idea what matters the business on. |
| 8 | But it doesn’t mean they’re husband and wife yet. | but it s not a desperate meaning yet | , but it’s not a mere of righteousness at all. | But it’s not that it’s meaningless at all. | But it’s not a mere form of righteousness. |
| 9 | Those who give are much happier. | those who give it away will be much happier than others | will be much happier people. | The Wait will be much happier. | Those who leave will be much happier happier than they are. |
| 10 | Having been enamored with the beautiful queen since before. | who has fallen for the beautiful queen before | evokes the longing of the beautiful flowers from before. | It gives me the scent of the beautiful flower before. | It has brought the fragrance of the beautiful flower flowers from the past. |
| 11 | I always feel that this person’s recognition is extremely valuable to me. | additionally it will refuse to enter if found with a criminal record charge at the border | , they refuse to interfere if they identify the criminal victim in the. | Additionally, they refuse to interfere if they identify the suspect on the border. | Additionally, they will refuse notice if identifying someone with a criminal record on the border. |
| 12 | Because of that kid, my family had to accept her as a daughter-in-law. | perform excellently compared to their competitors | ing compared to the competitors of the competitors; it’s a well-of thing. | It’s much better than the competitors, and it’’s better to better. | A maximums of skill compared to their competitors |
| 13 | The group’s YouTube channel has gained more popularity. | the group s youtube channel has received a lot of love | ’s drug to receive received much more affection. | The group’s drug has received more affection. | The group’s drug has received more affection. |
| 14 | Hey, Sian, I love her and I want to marry her. | listen siam i love nita and i want to marry her | , I, I, N, and I want to marry her. | Hey, I love Nita, and I want to marry her. | Listen, Sam, I love N, and I want to marry her. |
| 15 | The pass showcased the English midfielder’s all-round ability | on may 30 the german national defense minister | 30: German Minister of Defense Defense, Minister | May 30, German Minister of Public Defense | On May 30, the German Defense and Defense Minister |
| 16 | If you do what others do, you’ll only get what others have. | if you follow what the others do you ll only get what others have | follows what others do, you you’ll only get what others have. | If you do what others do, you will only get what you others have. | If you do what the others do, you’ll only get what you have and what others have. |
| 17 | Probably she won’t eat it; you guys go ahead and eat. | i m not afraid of you at all | , I don’t eat. Mom Mom, I eat eat. | Dad, don’t eat, Mom. Don’t eat. | Dad probably won’t eat eat; Mom just don’ to eat. |
| 18 | Clearly, this has had a great effect. | clearly this has had a great effect on it | , this has made a great impact. | Clearly, this has brought great profits. | Clearly, this has a huge deal of potential,, a great deal. |
| 19 | Just as dawn broke and filial piety returned, the King of Zhao had died. | at dawn when the filialen returned the million king was dead | in the dawn morning of the emperor returning, the the million king died. | At dawn, when the filial Huệ returned, the king had died. | At dawn, when the filial Huệ returned, the king had died. |
| 20 | People rummaged through the corpses of Muslims who had been brutally killed to see if their jackets or shoes were better than theirs. | people searched for mosss who who who killed them were fier brutally to see whether their jacket or their shoes were better than them or not | police who killed the dead bodies brutally to to see whether they’re their clothes or their shoes than than themselves or not. | Everyone searched for the humans who killed them brutally to see whether their clothes, clothes, or shoes were their their better than not. | Everyone searched for the mass, who killed them to their honest just to see whether their clothes shoes were better than mine or not. |

## Run Settings

| Setting | v1 (predicted) | mmBERT-small pilot 10k (oracle) | New Model (predicted) |
| --- | --- | --- | --- |
| Model / Repo ID | aiai-laboratory/diffusion-speech-translation-from-vi-v1 | aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot | aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length |
| Checkpoint Format | legacy/v1 | pruned/mmBERT | pruned/mmBERT (`length_mode=syllable`) |
| Dataset ID | aiai-laboratory/vietspeech-validation-translated | aiai-laboratory/vietspeech-validation-translated | aiai-laboratory/vietspeech-validation-translated |
| Split | validation | validation | validation |
| Limit | 100 | 100 | 100 (and full 10,261) |
| Batch Size | 16 | 128 | 128 |
| Iterations | 10 | 10 | 10 |
| Strategy | reparam-uncond-deterministic-cosine | reparam-uncond-deterministic-cosine | reparam-uncond-deterministic-cosine |
| Length Mode / Oracle Length | False | oracle | predicted (`length_beam=1`, `SyllableLengthPredictor`) |
| Calibrated Buffer (`ratio`, `min`) | N/A | N/A | `infer_buffer_ratio=0.20`, `infer_buffer_min=5` |
| Length Predictor Accuracy (dev / val) | N/A | N/A | `syl_mae=0.5628` / `2.4232`, `en_mae=2.5788` / `3.8537`, `cov=97.34%` / `91.15%` |
| Max Length | 64 | 64 | 64 (unused in predicted mode; `max_target_len=128`) |
| Device / GPU | None | cuda (`NVIDIA H100 80GB HBM3`) | cuda (`NVIDIA H100 80GB HBM3`) |
