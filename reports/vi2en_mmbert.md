# vi-to-en Evaluation Report (mmBERT-small vs v1 Baseline)

Evaluation report for offline Vietnamese-to-English (`vi -> en`) discrete diffusion speech translation models on `aiai-laboratory/vietspeech-validation-translated`.

## Comparison Table

| Metric | v1 (predicted) | New Model (oracle) | New Model (predicted) |
| --- | ---: | ---: | ---: |
| BLEU-1 (norm) | 38.02 | TBD | TBD |
| BLEU-2 (norm) | 28.83 | TBD | TBD |
| BLEU-3 (norm) | 22.51 | TBD | TBD |
| BLEU-4 (norm) | 17.74 | TBD | TBD |
| BLEU-1 (raw) | 28.67 | TBD | TBD |
| BLEU-2 (raw) | 19.85 | TBD | TBD |
| BLEU-3 (raw) | 13.99 | TBD | TBD |
| BLEU-4 (raw) | 9.90 | TBD | TBD |
| chrF++ (norm) | 40.07 | TBD | TBD |
| chrF++ (raw) | 33.17 | TBD | TBD |
| Avg time / sample (s) | 0.097s | TBD | TBD |
| RTF | 0.0238 | TBD | TBD |
| Speed (tok/s) | 162.7 | TBD | TBD |
| Mean pred length (tok) | 15.81 | TBD | TBD |
| Mean ref length (tok) | N/A | TBD | TBD |
| Length ratio (pred/ref) | N/A | TBD | TBD |
| Canvas cut rate | N/A | TBD | TBD |
| 3-gram repeat rate | 0.110 | TBD | TBD |
| Non-Latin char rate | 0.060 | TBD | TBD |

> Note: Only the v1 baseline JSON was provided. Placeholder columns for the new mmBERT-small model (`oracle` and `predicted` length) are marked `TBD` until those evaluation JSON files are passed to `make_vi2en_report.py`.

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

| # | Reference | v1 (predicted) | New Model (oracle) | New Model (predicted) |
| ---: | --- | --- | --- | --- |
| 1 | Mir Tobacco Company, 1929 | the company of the tobaccos is one thousand nine hundred twenty nine | TBD | TBD |
| 2 | They may try to exert more control over their environment or circumstances. | they can try to gain more control over their environment or their circumstances | TBD | TBD |
| 3 | If the kids want to eat anything, let them eat it. | some victims wounded and missings reported that | TBD | TBD |
| 4 | Therefore, divide the feng land into five parts. | therefore divide the soil into five parts | TBD | TBD |
| 5 | They consider me a future friend; after that, I got another pen name: Ant. | so that they can be like their true friends in the future i vell added a more title na na little ants in the future | TBD | TBD |
| 6 | Continue eating and watch as the heavy drinkers compete in drinking contests. | continue to enjoy meals and watch the high ranking seniors compete against each other | TBD | TBD |
| 7 | I wonder if there’s anything wrong with the junior manager. | i wonder what the former manager is doing | TBD | TBD |
| 8 | But it doesn’t mean they’re husband and wife yet. | but it s not a desperate meaning yet | TBD | TBD |
| 9 | Those who give are much happier. | those who give it away will be much happier than others | TBD | TBD |
| 10 | Having been enamored with the beautiful queen since before. | who has fallen for the beautiful queen before | TBD | TBD |
| 11 | I always feel that this person’s recognition is extremely valuable to me. | additionally it will refuse to enter if found with a criminal record charge at the border | TBD | TBD |
| 12 | Because of that kid, my family had to accept her as a daughter-in-law. | perform excellently compared to their competitors | TBD | TBD |
| 13 | The group’s YouTube channel has gained more popularity. | the group s youtube channel has received a lot of love | TBD | TBD |
| 14 | Hey, Sian, I love her and I want to marry her. | listen siam i love nita and i want to marry her | TBD | TBD |
| 15 | The pass showcased the English midfielder’s all-round ability | on may 30 the german national defense minister | TBD | TBD |
| 16 | If you do what others do, you’ll only get what others have. | if you follow what the others do you ll only get what others have | TBD | TBD |
| 17 | Probably she won’t eat it; you guys go ahead and eat. | i m not afraid of you at all | TBD | TBD |
| 18 | Clearly, this has had a great effect. | clearly this has had a great effect on it | TBD | TBD |
| 19 | Just as dawn broke and filial piety returned, the King of Zhao had died. | at dawn when the filialen returned the million king was dead | TBD | TBD |
| 20 | People rummaged through the corpses of Muslims who had been brutally killed to see if their jackets or shoes were better than theirs. | people searched for mosss who who who killed them were fier brutally to see whether their jacket or their shoes were better than them or not | TBD | TBD |

## Run Settings

| Setting | v1 (predicted) |
| --- | --- |
| Model / Repo ID | aiai-laboratory/diffusion-speech-translation-from-vi-v1 |
| Dataset ID | aiai-laboratory/vietspeech-validation-translated |
| Limit | 100 |
| Batch Size | 16 |
| Iterations | 10 |
| Strategy | reparam-uncond-deterministic-cosine |
| Oracle Length (legacy) | False |
| Max Length | 64 |
| Device (requested) | None |
