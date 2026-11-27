MMD x 1000 between 2,000 generated points and 2,000 real ones (lower = closer). 'real' compares two real samples (the best possible); 'noise' is pure Gaussian noise. Columns after 'plain MLP' use the model with Fourier input features.

| Shape | real | plain MLP, DDPM 100 | DDPM 100 | DDIM 50 | DDIM 20 | DDIM 10 | DDIM 5 | noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| spiral | 0.8 | 2.9 | 1.0 | 1.4 | 1.5 | 4.1 | 30.4 | 45.2 |
| moons | 1.1 | 3.1 | 1.3 | 1.4 | 1.7 | 3.7 | 26.0 | 41.2 |
| heart | 0.7 | 1.6 | 0.6 | 0.7 | 0.9 | 2.8 | 20.7 | 53.7 |
| rings | 1.2 | 3.6 | 2.3 | 1.9 | 2.1 | 3.6 | 13.7 | 11.4 |
