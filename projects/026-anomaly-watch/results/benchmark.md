Trained on 400 normal frames (light drifting, flickering, lamp switching), tested on 500 frames with two visits.

| Detector | Visitor frames caught | False alarms | AUC |
| --- | --- | --- | --- |
| frame difference | 0% | 0.0% | 0.48 |
| average background | 0% | 0.0% | 0.53 |
| PCA | 100% | 0.0% | 1.00 |

PCA with 8 components explains 99.9% of the variation in normal frames.

| PCA components | AUC | Caught | False alarms |
| --- | --- | --- | --- |
| 1 | 0.58 | 79% | 65.7% |
| 2 | 1.00 | 100% | 22.4% |
| 4 | 1.00 | 100% | 0.0% |
| 8 | 1.00 | 100% | 0.0% |
| 16 | 1.00 | 100% | 0.0% |
