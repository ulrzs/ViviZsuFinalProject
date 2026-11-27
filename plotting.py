from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def plot_saved_results(results_dir: Path = RESULTS_DIR):
    #comprare saved results from different runs/solvers by plotting the metrics over time
    files = sorted(results_dir.glob("run_*.npz"))
    if not files:
        print(f"No saved runs found in '{results_dir}'. Run an animation first.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()

    for path in files:
        data = np.load(path)
        label = str(data["solver"])
        t = data["time"]

        axes[0].plot(t, data["spread"], label=label)
        axes[1].plot(t, data["order"], label=label)
        axes[2].plot(t, data["avg_speed"], label=label)
        axes[3].plot(t, data["min_crow_dist"], label=label)

    titles = [
        "Average Flock Spread",
        "Flock Order Parameter (Alignment)",
        "Average Pigeon Speed",
        "Nearest Pigeon Distance to Crow",
    ]
    ylabels = ["Spread", "Order [0..1]", "Speed", "Distance"]

    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_xlabel("Simulation Time")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_order_vs_chaos(*args, **kwargs):
    """
    Placeholder: Plot how flock order parameter changes across noise levels.

    Planned inputs:
      - noise_levels: 1D array/list of tested steering noise values
      - order_values: corresponding mean/final flock order parameters [0..1]
      - optional spread_values or error bars across seeds/solvers
    """
    raise NotImplementedError("Order vs. chaos plotting is not implemented yet.")


def plot_speed_distribution(*args, **kwargs):
    """
    Placeholder: Plot pigeon speed histogram against a Maxwell-Boltzmann curve.

    Planned inputs:
      - speeds: 1D array of sampled pigeon speeds across frames/birds
      - optional fitted/theoretical scale parameter for Maxwell-Boltzmann PDF
    """
    raise NotImplementedError("Speed distribution plotting is not implemented yet.")