"""Which detector notices the visitor without crying wolf at the lamp?

Trains each detector on the first 400 frames of the synthetic room video (no
visitor), then scores the remaining 500 (two visits). Writes
results/benchmark.md and assets/preview.png (score timelines + a heatmap).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from watch.detectors import PCA, Background, FrameDiff, Threshold, prepare
from watch.scene import video

ROOT = Path(__file__).parent
TRAIN = 400


def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    raw = list(video(900, seed=0))
    x = np.array([prepare(f) for f, _ in raw])
    y = np.array([h for _, h in raw])
    lines = ["Trained on 400 normal frames (light drifting, flickering, lamp switching), tested on 500 frames with two visits.", "",
             "| Detector | Visitor frames caught | False alarms | AUC |", "| --- | --- | --- | --- |"]
    timelines = {}
    for det in (FrameDiff(), Background(), PCA(8)):
        det.fit(x[:TRAIN])
        train_scores = [det.score(v) for v in x[:TRAIN]]
        th = Threshold().fit(train_scores[1:])
        s = np.array([det.score(v) for v in x[TRAIN:]])
        yt = y[TRAIN:]
        alarm = s > th.level
        lines.append(f"| {det.name} | {(alarm & yt).sum() / yt.sum():.0%} | {(alarm & ~yt).sum() / (~yt).sum():.1%} "
                     f"| {auc(s[~yt], s[yt]):.2f} |")
        timelines[det.name] = (s, th.level)
        print(lines[-1])
    pca = PCA(8).fit(x[:TRAIN])
    lines += ["", f"PCA with 8 components explains {pca.explained:.1%} of the variation in normal frames.", "",
              "| PCA components | AUC | Caught | False alarms |", "| --- | --- | --- | --- |"]
    for k in (1, 2, 4, 8, 16):
        p = PCA(k).fit(x[:TRAIN])
        th = Threshold().fit([p.score(v) for v in x[:TRAIN]])
        s = np.array([p.score(v) for v in x[TRAIN:]])
        yt = y[TRAIN:]
        alarm = s > th.level
        lines.append(f"| {k} | {auc(s[~yt], s[yt]):.2f} | {(alarm & yt).sum() / yt.sum():.0%} | {(alarm & ~yt).sum() / (~yt).sum():.1%} |")
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(raw, timelines, pca, y)


def figure(raw, timelines, pca, y):
    fig = plt.figure(figsize=(14, 6.4), facecolor="#0e1016")
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 2.2])
    frame_t = 560
    frame = raw[frame_t][0]
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(frame, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"frame {frame_t}: visitor standing still", color="#e6e9f0", fontsize=10)
    ax.axis("off")
    ax = fig.add_subplot(gs[:, 1])
    ax.imshow(pca.heatmap(prepare(frame)), cmap="magma")
    ax.set_title("what PCA can't explain", color="#e6e9f0", fontsize=10)
    ax.axis("off")
    t = np.arange(TRAIN, len(raw))
    for i, (name, (s, level)) in enumerate(timelines.items()):
        ax = fig.add_subplot(gs[i, 2])
        ax.set_facecolor("#0e1016")
        yt = y[TRAIN:]
        ax.fill_between(t, 0, s.max() * 1.1, where=yt, color="#ff7a9a", alpha=0.15, lw=0)
        ax.plot(t, s, color="#7ee8c8", lw=1)
        ax.axhline(level, color="#ffbe5a", lw=1, ls="--")
        ax.set_ylabel(name, color="#c8d0e0", fontsize=9)
        ax.tick_params(colors="#8a93a6", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333a48")
    fig.text(0.62, 0.005, "pink = visitor in view, dashed = alarm threshold", color="#8a93a6", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "preview.png", dpi=100, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
