AUC: the chance a detector scores a random stego image above a random clean one. 0.5 = guessing, 1.0 = perfect.
Detectors are trained on 300 image pairs and tested on 150 different pairs, for each setting.

| Hiding method | Payload (of capacity) | Chi-square test | Learned detector |
| --- | --- | --- | --- |
| replace | 100% | 0.96 | 0.99 |
| replace | 50% | 0.80 | 0.94 |
| replace | 20% | 0.61 | 0.61 |
| replace | 5% | 0.53 | 0.50 |
| match | 100% | 0.45 | 0.67 |
| match | 50% | 0.50 | 0.51 |
| match | 20% | 0.51 | 0.49 |
| match | 5% | 0.50 | 0.50 |
