"""A denoising diffusion model (DDPM, Ho et al. 2020), written out for 2D points.

Forward process (fixed, no learning): over T = 100 steps, add a little Gaussian
noise each step until the shape is pure noise. Thanks to a closed form, a
point at any step t can be made in one go:

    x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * noise

Training: pick a real point x_0, a random step t and random noise; make x_t;
ask a small network to guess the noise from (x_t, t). Loss = squared error.

Sampling: start from pure noise and walk back from t = T to 0, each step
removing the noise the network predicts (and adding back a little fresh noise,
except at the last step). DDIM sampling skips steps for a faster, deterministic walk.
"""
import math

import torch
from torch import nn

T = 100


def schedule(T=T, kind="linear"):
    """Noise levels for each step.

    linear - betas rise evenly (the original DDPM recipe)
    cosine - abar follows a cosine curve (Nichol & Dhariwal, 2021), which spends
             more steps at low noise, where fine detail is decided
    """
    if kind == "cosine":
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = (f[1:] / f[0]).float()
        betas = (1 - abar / torch.cat([torch.ones(1), abar[:-1]])).clamp(max=0.999)
        alphas = 1 - betas
        return betas, alphas, torch.cumprod(alphas, 0)
    if kind != "linear":
        raise ValueError(kind)
    betas = torch.linspace(1e-4, 0.05, T)
    alphas = 1 - betas
    abar = torch.cumprod(alphas, 0)
    return betas, alphas, abar


def time_embedding(t, dim=32):
    """Sinusoidal embedding of the step number, like transformer position encodings."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000) * torch.arange(half) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], 1)


class Denoiser(nn.Module):
    """MLP that guesses the noise from (noisy point, step).

    With fourier=True the point is also given as sin/cos at 4 frequencies. Plain
    MLPs are biased towards smooth functions and blur fine, repeating detail
    (like three close rings); Fourier features let them represent it.
    """

    def __init__(self, hidden=128, fourier=True, schedule_kind="linear", target="eps"):
        super().__init__()
        if target not in TARGETS:
            raise ValueError(target)
        self.fourier = fourier
        self.schedule_kind = schedule_kind        # samplers must use the schedule the model was trained with
        self.target = target                      # what the network outputs: see TARGETS
        self.register_buffer("freqs", 2.0 ** torch.arange(4))
        extra = 16 if fourier else 0
        self.net = nn.Sequential(nn.Linear(2 + extra + 32, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, x, t):
        parts = [x]
        if self.fourier:
            a = x[..., None] * self.freqs
            parts += [torch.sin(a).flatten(1), torch.cos(a).flatten(1)]
        return self.net(torch.cat(parts + [time_embedding(t)], 1))


def noisy(x0, t, abar, noise):
    a = abar[t][:, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


# What the network is trained to output. All three carry the same information:
#   eps - the noise that was added (Ho et al., 2020)
#   x0  - the clean point itself
#   v   - sqrt(abar) * eps - sqrt(1 - abar) * x0 (Salimans & Ho, 2022), which stays
#         well scaled at both ends of the schedule
TARGETS = ("eps", "x0", "v")


def target_value(kind, x0, noise, a):
    """The training target for a batch, where a = abar[t][:, None]."""
    if kind == "eps":
        return noise
    if kind == "x0":
        return x0
    return a.sqrt() * noise - (1 - a).sqrt() * x0


def predict_eps_x0(model, x, t, abar):
    """Run the model and convert its output, whatever the target, to (eps, x0) estimates."""
    out = model(x, torch.full((len(x),), int(t)))
    a = abar[t]
    kind = getattr(model, "target", "eps")
    if kind == "eps":
        eps = out
        x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
    elif kind == "x0":
        x0 = out
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
    else:                                  # x = sqrt(a) x0 + sqrt(1-a) eps and v = sqrt(a) eps - sqrt(1-a) x0
        x0 = a.sqrt() * x - (1 - a).sqrt() * out
        eps = (1 - a).sqrt() * x + a.sqrt() * out
    return eps, x0


def train(data, iters=4000, batch=512, lr=2e-3, seed=0, log_every=500, log=print, fourier=True, schedule_kind="linear",
          target="eps"):
    torch.manual_seed(seed)
    data = torch.as_tensor(data)
    model = Denoiser(fourier=fourier, schedule_kind=schedule_kind, target=target)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    _, _, abar = schedule(kind=schedule_kind)
    losses = []
    for it in range(iters):
        x0 = data[torch.randint(len(data), (batch,))]
        t = torch.randint(0, T, (batch,))
        noise = torch.randn_like(x0)
        want = target_value(target, x0, noise, abar[t][:, None])
        loss = ((model(noisy(x0, t, abar, noise), t) - want) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log and (it % log_every == 0 or it == iters - 1):
            log(f"iter {it:5d}  loss {loss.item():.4f}")
    return model, losses


@torch.no_grad()
def sample_ddpm(model, n, seed=0, keep_every=None):
    """Full 100-step reverse process. Returns final points (and snapshots if keep_every)."""
    g = torch.Generator().manual_seed(seed)
    betas, alphas, abar = schedule(kind=getattr(model, "schedule_kind", "linear"))
    x = torch.randn(n, 2, generator=g)
    snaps = [x.clone()]
    for t in range(T - 1, -1, -1):
        eps, _ = predict_eps_x0(model, x, t, abar)
        mean = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        x = mean + (betas[t].sqrt() * torch.randn(n, 2, generator=g) if t > 0 else 0)
        if keep_every and t % keep_every == 0:
            snaps.append(x.clone())
    return (x, snaps) if keep_every else x


@torch.no_grad()
def sample_ddim(model, n, steps=20, seed=0, clip=3.0):
    """Deterministic DDIM sampling with fewer steps (Song et al., 2021).

    Each step estimates the clean point x0 = (x - sqrt(1 - abar) eps) / sqrt(abar).
    With the cosine schedule abar is almost 0 at the first step, so that division
    blows tiny errors up enormously. Clipping x0 to the data's range (every shape
    lies within +-2) keeps the walk stable; clip=None turns it off.
    """
    g = torch.Generator().manual_seed(seed)
    _, _, abar = schedule(kind=getattr(model, "schedule_kind", "linear"))
    ts = torch.linspace(T - 1, 0, steps).long()
    x = torch.randn(n, 2, generator=g)
    for i, t in enumerate(ts):
        eps, x0 = predict_eps_x0(model, x, t, abar)
        if clip is not None:
            x0 = x0.clamp(-clip, clip)
        a_next = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
        x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
    return x


def mmd(a, b, scale=0.2):
    """Maximum mean discrepancy with a Gaussian kernel: 0 when two point clouds match in distribution."""
    a, b = torch.as_tensor(a), torch.as_tensor(b)

    def k(x, y):
        return torch.exp(-torch.cdist(x, y) ** 2 / (2 * scale ** 2)).mean()

    return float(k(a, a) + k(b, b) - 2 * k(a, b))
