"""Static plots shared by the experiment scripts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def panel_plot(summary: pd.DataFrame, panels: dict[str, str], path: str, metric: str = "RMSE_mean") -> None:
    """One subplot per panel (summary['panel']), one line per method, logarithmic vertical axis."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), squeeze=False)
    for ax, (panel, xlabel) in zip(axes[0], panels.items()):
        sub = summary[summary.panel == panel]
        for method, g in sub.groupby("method", sort=False):
            g = g.sort_values("x")
            ax.plot(g["x"].astype(float), g[metric], marker="o", label=method)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mean test RMSE")
        ax.set_title(f"panel ({panel})")
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
