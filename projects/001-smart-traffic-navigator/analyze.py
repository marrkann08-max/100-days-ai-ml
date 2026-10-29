"""Summarise traffic_experiments.csv: average route time and route choice per condition.

    py analyze.py              print the summary and show the chart
    py analyze.py --no-show    just save traffic_comparison.png (for scripts)
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
data = pd.read_csv(HERE / "traffic_experiments.csv")
if data.empty:
    sys.exit("No experiments logged yet: run main.py and press T a few times.")

summary = data.groupby("traffic_condition").agg(
    runs=("route_time_minutes", "size"),
    average_minutes=("route_time_minutes", "mean"),
    road_AE_minutes=("road_AE_minutes", "mean"),
)
print(summary.round(2).to_string(), "\n")

print("Route chosen in each condition:")
routes = data.groupby(["traffic_condition", "fastest_route"]).size().rename("runs")
print(routes.to_string(), "\n")

if {"Normal", "Congested"} <= set(summary.index):
    normal, jam = summary.loc["Normal", "average_minutes"], summary.loc["Congested", "average_minutes"]
    road = summary.loc["Congested", "road_AE_minutes"] / summary.loc["Normal", "road_AE_minutes"]
    print(f"The jam made road E-A {road:.1f}x slower but the trip only {jam / normal - 1:.0%} longer "
          f"(+{jam - normal:.1f} min), because the navigator switched routes.")

order = [c for c in ("Normal", "Congested") if c in summary.index] + [c for c in summary.index if c not in ("Normal", "Congested")]
plt.bar(order, summary.loc[order, "average_minutes"], color=["#38bdf8", "#f87171", "#a3e635"][:len(order)])
plt.title("Impact of Traffic Congestion")
plt.xlabel("Traffic Condition")
plt.ylabel("Average Route Time (minutes)")
plt.ylim(0, summary["average_minutes"].max() + 3)
plt.tight_layout()
plt.savefig(HERE / "traffic_comparison.png")
if "--no-show" not in sys.argv:
    plt.show()
