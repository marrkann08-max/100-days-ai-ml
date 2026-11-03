# Filter study

Synthetic 20 s head path at 30 fps (still, slow sway, 15 cm leans in 0.3 s), noise of a 1 px landmark error at 60 cm, 10 runs.

| Filter | Jitter when still | Error while moving fast |
| --- | ---: | ---: |
| no filter | 1.44 cm | 1.39 cm |
| moving average, alpha 0.3 | 0.74 cm | 2.37 cm |
| moving average, alpha 0.1 | 1.94 cm | 4.72 cm |
| One Euro, min_cutoff 0.8, beta 0.08 (app default) | 0.68 cm | 1.55 cm |
| One Euro, min_cutoff 0.3, beta 0.08 | 0.64 cm | 1.64 cm |
| One Euro, min_cutoff 0.8, beta 0.3 | 0.90 cm | 1.17 cm |
| One Euro, min_cutoff 0.3, beta 0.3 | 0.89 cm | 1.18 cm |
