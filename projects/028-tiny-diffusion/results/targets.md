# Prediction targets

MMD x 1000 against 2,000 fresh real points (lower is better). Linear schedule, 5,000 training steps, same seeds for every target.

| Shape | Target | Real (floor) | DDPM 100 | DDIM 20 | DDIM 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| spiral | noise (eps) | 0.8 | 1.0 | 1.5 | 4.1 |
| spiral | clean point (x0) | 0.8 | 6.9 | 3.1 | 3.8 |
| spiral | v | 0.8 | 1.0 | 1.6 | 4.2 |
| rings | noise (eps) | 1.2 | 2.3 | 2.1 | 3.6 |
| rings | clean point (x0) | 1.2 | 5.9 | 3.4 | 4.1 |
| rings | v | 1.2 | 1.7 | 1.5 | 3.2 |
