# Integrators

Figure-eight orbit (period 5.26), 50 periods.

| Method | Force evaluations per step | dt | Worst energy error | Energy error at the end | Drift from start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler | 1 | 0.01 | 6.9e+00 | 6.9e+00 | 304.920 |
| Leapfrog (app) | 2 | 0.01 | 8.5e-05 | 1.2e-07 | 0.022 |
| RK4 | 4 | 0.01 | 3.3e-07 | 3.3e-07 | 0.001 |
| Euler | 1 | 0.002 | 5.7e-01 | 5.7e-01 | 1.739 |
| Leapfrog (app) | 2 | 0.002 | 3.4e-06 | 8.1e-14 | 0.000 |
| RK4 | 4 | 0.002 | 1.1e-10 | 1.1e-10 | 0.001 |
