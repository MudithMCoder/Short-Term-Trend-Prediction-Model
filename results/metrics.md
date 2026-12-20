### Test months, mean ± std over seeds

| variant | accuracy | macro_f1 | balanced_accuracy | weighted_f1 | two_level_acc |
|---|---|---|---|---|---|
| IND-CNN | 0.393 ± 0.029 | 0.261 ± 0.019 | 0.302 ± 0.015 | 0.408 ± 0.028 | 0.562 ± 0.016 |
| META-IND-CNN | 0.428 ± 0.004 | 0.271 ± 0.015 | 0.287 ± 0.014 | 0.425 ± 0.023 | 0.561 ± 0.012 |
| UNI-CNN (headline) | 0.409 ± 0.018 | 0.274 ± 0.001 | 0.353 ± 0.011 | 0.405 ± 0.019 | 0.602 ± 0.008 |
| META-UNI-CNN | 0.453 ± 0.012 | 0.289 ± 0.005 | 0.347 ± 0.013 | 0.434 ± 0.007 | 0.616 ± 0.015 |

### Floors (pooled test days)

| floor | accuracy | macro_f1 | two_level_acc | n |
|---|---|---|---|---|
| majority class | 0.498 | 0.206 | 0.550 | 211 |
| majority direction (2-level) |  |  | 0.550 | 211 |
| always fall | 0.550 | 0.177 | 0.602 | 211 |

Headline variant: UNI-CNN, chosen on the 2026-04 mock month before any test month was touched (CLAUDE.md 4.10-4.11).
