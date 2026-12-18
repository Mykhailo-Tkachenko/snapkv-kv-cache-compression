# SnapKV: training-free KV-cache compression

A from-scratch reimplementation of **SnapKV** (Li et al., NeurIPS 2024, [arXiv:2404.14469](https://arxiv.org/abs/2404.14469)), tested with Qwen2.5-0.5B on passkey retrieval. Bonus activity for *Modern Architectures for Language Models* (KSE).

## Idea

The last `w` prompt tokens (the observation window, where the question usually sits) already attend to the positions that generation will need. Once after prefill, for every layer and KV head, SnapKV:

1. sums the window's attention per prefix position,
2. applies 1D max pooling (kernel 7) so that whole spans survive,
3. keeps the top `budget − w` positions plus the window.

No training is involved. Only the cache used for decoding shrinks.

## Setup

- **Model:** Qwen2.5-0.5B base, float32, GQA (14 query heads / 2 KV heads), on a Kaggle T4. The full run takes 4.9 min.
- **Task:** a 5-digit key hidden at depth 10/50/90% of a 4,096-token random-sentence haystack, 10 trials per depth.
- **Methods at equal budget:** Full, sliding window, StreamingLLM (4 sinks), SnapKV, SnapKV + 4 sinks (modification), SnapKV without pooling (ablation).
- **Checks:** a full-budget cache matches a plain forward pass, and a pruned cache matches a masked forward pass (max logit difference about 2e-5).

## Results

Mean accuracy over depths (Full = 1.00 at 96 MB):

| Budget | KV cache | Sliding window / StreamingLLM | SnapKV (= + sinks) | SnapKV, no pooling |
|---:|---:|---:|---:|---:|
| 128 | 3.0 MB | 0.00 | 0.10 | 0.00 |
| 256 | 6.0 MB | 0.00 | 0.60 | 0.00 |
| 512 | 12.0 MB | 0.33 | **0.97** | 0.00 |
| 1024 | 24.0 MB | 0.33 | **1.00** | 0.00 |

![Passkey accuracy](passkey.png)

## Findings

- **8× smaller cache, almost no loss.** At 512 positions SnapKV reaches 97%. Sliding window and StreamingLLM find the key only when it falls inside the recent window (depth 0.9).
- **Sinks add nothing.** SnapKV + sinks matches SnapKV in every cell, because the first token already gets the highest attention score and is selected anyway.
- **Pooling is essential.** Without it, accuracy is 0% even at 1024, although 78% of needle tokens are still kept. The model outputs only the start of the key (`312` instead of `31081`), because top-k on raw scores keeps the words around the key but drops the digits (digits kept: 48% vs 74% with pooling at depth 0.1).
- **The deepest needle is the hardest** (at 256: 20 / 70 / 90% for depths 0.1 / 0.5 / 0.9). Not every layer has to keep the needle: the worst layer keeps almost none of it even when retrieval succeeds.

## Limitations

The question must come at the end of the prompt. Prefill stays quadratic, and generated tokens still grow the cache. The haystack is synthetic, there is only one small model, and 10 trials per cell give a resolution of 0.1.

## Reproduce

Open `snapkv_lab.ipynb` on Kaggle or Colab with a T4 and run all cells (it pins `transformers==4.57.6`; everything is seeded). The run writes `results.csv` and `passkey.png`.

## AI usage disclosure

Claude (Anthropic) helped with paper selection, explanations and code (notebook scaffold, baselines, tests, evaluation, ablation, diagnostics, plots) and drafted this README. My own work: … Chat transcript: …
