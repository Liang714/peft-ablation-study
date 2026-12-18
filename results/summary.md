## Results by run

| Run | Task F1 % | Task EM % | MMLU % [95% CI] | F1 gain vs baseline (pts) | MMLU change vs baseline (pts) | Seeds | Train time (h) | Peak GPU memory (GB) | Trainable params |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 29.43 | 1.27 | 34.67 [27.5–42.6] | — | — | 1 | — | — | — |
| full_finetune | 51.30 | 9.55 | 40.00 [32.5–48.0] | +21.87 | +5.33 | 1 | 2.06 | 11.6 | — |

MMLU intervals are Wilson 95% intervals for one run. ± is the standard deviation over seeds.

## Paired comparison with full_finetune (same test examples and MMLU questions)

| Run | Δ F1 (pts) [95% CI] | p (Holm) | Δ EM (pts) | p (Holm) | Δ MMLU (pts) | p (Holm) |
|---|---|---|---|---|---|---|
| baseline | needs re-evaluation with per-example scores | — | — | — | — | — |

Δ = run minus reference. F1: paired bootstrap (10,000 resamples). EM and MMLU: exact McNemar. p-values are Holm-corrected over all runs compared with the reference.

Evaluated before per-example scores were saved (re-run scripts/evaluate.py to enable paired tests): baseline, full_finetune.
