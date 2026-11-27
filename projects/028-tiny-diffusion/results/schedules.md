# Noise schedules

MMD x 1000 against 2,000 fresh real points (lower is better).

| Shape | Real (floor) | Linear, DDPM 100 | Cosine, DDPM 100 | Linear, DDIM 20 | Cosine, DDIM 20 | Cosine, DDIM 20, no x0 clipping |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spiral | 0.8 | 1.0 | 0.9 | 1.5 | 8.5 | 41.8 |
| rings | 1.2 | 2.3 | 2.5 | 2.1 | 6.2 | 37.9 |
