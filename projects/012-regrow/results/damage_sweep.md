# Damage sweep (flower)

Grown 150 steps, a hole of radius r cut at the centre, then 150 steps to heal. 8 runs per radius; the grid is 32 x 32.

| Hole radius | Error right after the cut | Error after healing | Runs healed (< 0.01) |
| ---: | ---: | ---: | ---: |
| 0 | 0.0040 | 0.0044 ± 0.0012 | 8/8 |
| 2 | 0.0115 | 0.0042 ± 0.0010 | 8/8 |
| 4 | 0.0291 | 0.0055 ± 0.0007 | 8/8 |
| 6 | 0.0517 | 0.0113 ± 0.0018 | 3/8 |
| 8 | 0.0754 | 0.0420 ± 0.0044 | 0/8 |
| 10 | 0.0970 | 0.0819 ± 0.0024 | 0/8 |
| 12 | 0.1042 | 0.1041 ± 0.0001 | 0/8 |
| 14 | 0.1042 | 0.1042 ± 0.0000 | 0/8 |
