# Day 028 — Tiny Diffusion

Image generators like Stable Diffusion start from pure static and remove noise step by step until a picture appears. Tiny Diffusion is the same algorithm in 2D: thousands of points start as a random cloud and, over 100 small steps, flow into a spiral, a heart or two interlocking moons. You can draw your own shape, and it learns to generate that in about ten seconds.

It's a from-scratch **DDPM** (Ho et al., 2020) with **DDIM** fast sampling (Song et al., 2021), in about 150 lines of PyTorch.

![Each row: 2,000 points of pure noise (left) turned into the target shape over 100 denoising steps](assets/preview.png)

## Run it

Python 3.11 or newer, CPU is fine. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m tinydiff
```

Trained models for the four shapes are in `models/` (150 KB each). `python benchmark.py` retrains them (about 4 minutes); `schedules.py`, `targets.py` and `seeds.py` regenerate the other result tables. After setup, Windows users can also double-click `run.cmd`.

| Key | Action |
| --- | --- |
| 1–4 | Spiral, moons, heart, rings |
| Space | Generate again from new noise |
| Drag | Draw your own shape (several strokes are fine) |
| Enter | Learn your drawing (~10 s), then generate it |
| C | Clear the drawing |
| D | Fast mode: a 20-step DDIM walk instead of 100 DDPM steps |
| P | Save a screenshot to `snapshots/` |

### Without the window

Generate points from a trained model and save them as CSV, for plotting or another program:

```powershell
.venv\Scripts\python -m tinydiff.export heart --n 2000 --steps 20 --out heart.csv
```

`--steps 100` runs the full DDPM walk and fewer uses DDIM; `--seed` makes runs repeatable and `--model` loads any saved model.

## How it works

**Forward process (no learning).** Take a real point and add a little Gaussian noise, 100 times, with the noise growing per step (β from 0.0001 to 0.05). After 100 steps the shape is gone. There's a shortcut to any step *t*:

```
x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε        ε ~ N(0, I),   ᾱ_t = ∏(1 − β)
```

**Training.** Pick a real point, a random step *t* and random noise ε, make *x_t*, and train a network to predict ε from (*x_t*, *t*). The loss is plain squared error. That's the whole training loop: 5,000 batches of 512 points, about 25 seconds on a laptop CPU.

**The network.** An MLP with 3 hidden layers of 128 units and SiLU activations. Its input is the noisy point, the step number as a 32-number sinusoidal embedding (like transformer position encodings), and **Fourier features** of the point (sin and cos at 4 frequencies); see the results for why.

**Sampling.** Start from pure noise and walk backwards from step 100 to 0. Each step removes the noise the network predicts and adds back a little fresh noise, except on the last step. **DDIM** takes the same model and walks back deterministically in fewer, bigger steps.

## Results

How close are generated points to real ones? MMD (maximum mean discrepancy, × 1000, lower is better) between 2,000 generated and 2,000 real points. "Real" compares two real samples, the best possible. "Noise" is where generation starts (`python benchmark.py`):

| Shape | Real (floor) | Plain MLP, 100 steps | **+ Fourier features, 100 steps** | DDIM 50 | DDIM 20 | DDIM 10 | DDIM 5 | Noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| spiral | 0.8 | 2.9 | **1.0** | 1.4 | 1.5 | 4.1 | 30.4 | 45.2 |
| moons | 1.1 | 3.1 | **1.3** | 1.4 | 1.7 | 3.7 | 26.0 | 41.2 |
| heart | 0.7 | 1.6 | **0.6** | 0.7 | 0.9 | 2.8 | 20.7 | 53.7 |
| rings | 1.2 | 3.6 | **2.3** | 1.9 | 2.1 | 3.6 | 13.7 | 11.4 |

- **Fourier features made the biggest difference.** A plain MLP is biased towards smooth functions, so it blurred the spiral's tight inner turns. Giving it sin/cos of the coordinates brought the spiral, moons and heart to within a hair of a second real sample.
- **DDIM gets 5× faster almost for free.** 20 steps instead of 100 barely changes quality. At 10 steps the shapes start to fuzz, and at 5 they fall apart.
- **Three concentric rings are the hardest shape**, and the model still doesn't fully solve them: it puts points at the right radii, but the rings blur together, as you can see in the preview. A bigger network, longer training and a 200-step schedule didn't fix it either. Separating thin structures that sit close together is exactly where small diffusion models struggle, and it's an honest place for the next experiment, such as predicting x₀ instead of the noise or using a radius-aware architecture.

### Does a cosine noise schedule help?

The rings are the open problem above, and a common fix is the **cosine schedule** (Nichol & Dhariwal, 2021). Checking it turned up something about the original: the linear schedule here never reaches pure noise. At the last step √ᾱ = 0.28, so 28% of the shape is still in the "noise" the model trains on, while sampling starts from true noise. The cosine schedule ends at exactly zero signal. `schedules.py` compares them with the same network and training ([table](results/schedules.md); MMD × 1000, lower is better):

| Shape | Real (floor) | Linear, 100 steps | Cosine, 100 steps | Linear, DDIM 20 | Cosine, DDIM 20 | Cosine, DDIM 20, no clipping |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spiral | 0.8 | 1.0 | **0.9** | 1.5 | 8.5 | 41.8 |
| rings | 1.2 | 2.3 | 2.5 | 2.1 | 6.2 | 37.9 |

- **With the full 100 steps, cosine is slightly better on the spiral and no help on the rings.** The rings problem isn't the schedule.
- **It breaks fast sampling.** DDIM estimates the clean point by dividing by √ᾱ, which is about 0 at the first cosine step, so tiny errors explode (41.8). Clipping that estimate to the data's range (`sample_ddim(..., clip=3.0)`, now the default) brings it down to 8.5, still far worse than linear. Clipping doesn't change the linear results.
- So the default stays linear, and the rings stay an open problem: next up is predicting x₀ directly instead of the noise.

### Predict the noise, the clean point, or v?

The network doesn't have to output the noise. It can output the clean point x₀ directly, or **v** = √ᾱ·ε − √(1 − ᾱ)·x₀ (Salimans & Ho, 2022), a mix of the two that stays well scaled at both ends of the schedule. All three carry the same information, and the samplers convert any of them back to (ε, x₀) (`train(..., target="v")`). `targets.py` keeps everything else fixed ([table](results/targets.md); MMD × 1000, lower is better):

| Shape | Real (floor) | Noise (ε), 100 steps | x₀, 100 steps | **v, 100 steps** | Noise, DDIM 20 | x₀, DDIM 20 | **v, DDIM 20** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| spiral | 0.8 | 1.0 | 6.9 | **1.0** | 1.5 | 3.1 | 1.6 |
| rings | 1.2 | 2.3 | 5.9 | **1.7** | 2.1 | 3.4 | **1.5** |

- **Predicting x₀ directly was the wrong idea.** It is worse on both shapes, 6.9 instead of 1.0 on the spiral. At low noise, ε is recovered from x₀ by dividing by √(1 − ᾱ), which is close to 0, so small errors in x₀ become large errors in the step.
- **v-prediction is the first change that helps the rings**: 2.3 → 1.7 with 100 steps, and 1.5 with DDIM 20, without hurting the spiral. The rings are still above the 1.2 floor, so they're better, not solved.
- The shipped models stay ε-prediction so the earlier tables remain reproducible; v is one argument away.

### How big does a difference have to be?

Every table above samples from a single noise seed. `seeds.py` reloads the shipped models and repeats the measurement over 10 seeds, each with new noise and a new real reference ([table](results/seeds.md); MMD × 1000, mean ± standard deviation):

| Shape | Real (floor) | 100 steps | DDIM 20 | DDIM 10 |
| --- | ---: | ---: | ---: | ---: |
| spiral | 1.0 ± 0.5 | 1.1 ± 0.4 | 1.4 ± 0.4 | 3.9 ± 0.6 |
| moons | 0.9 ± 0.2 | 1.1 ± 0.2 | 1.3 ± 0.2 | 3.1 ± 0.4 |
| heart | 0.9 ± 0.4 | 0.9 ± 0.2 | 1.3 ± 0.3 | 3.4 ± 0.5 |
| rings | 1.0 ± 0.2 | 2.6 ± 0.3 | 2.4 ± 0.3 | 3.8 ± 0.5 |

- **Differences under about 0.5 are within sampling noise.** The spiral, moons and heart at 100 steps are indistinguishable from a second real sample, and so is the choice between ε and v on the spiral (1.0 vs. 1.0).
- **The large effects are real**: DDIM 10 is worse than 100 steps on every shape, and the rings sit well above their floor (2.6 ± 0.3 against 1.0 ± 0.2).
- **The v-prediction gain on the rings (2.3 → 1.7) is about two standard deviations**: likely real but modest, and it comes from one training run, so it's worth confirming with more training seeds.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that the noise schedule ends near pure noise, that the forward process has the right variance, time-embedding shape and range, that MMD is 0 for identical clouds and large for different ones, that all shapes stay in range, that a short training run lowers the loss and generates something closer to the data than noise, that the ε, x₀ and v targets all convert back to the same noise and clean point (and train), and that the CSV exporter writes one row per point and repeats for a seed.
