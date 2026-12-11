"""Plot the four Table 4 contrasts using their recorded species-paired intervals."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

TABLES = Path(__file__).resolve().parents[1] / "evidence/physpec-table4-20261211/tables"


def read_table(name):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def signed(value, precision=4):
    return f"{value:+.{precision}f}".replace("-", "−") if value else "0"


def panel(ax, xlim, ticks, title, subtitle, color, rows):
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.46, 1.62)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: signed(x, 2)))
    ax.set_yticks([1, 0], [f"{k}\n{r['scored_species']} species" for k, r in rows], linespacing=1.5)
    ax.tick_params(axis="y", colors="#25384b", labelsize=11, pad=12, length=0)
    ax.tick_params(axis="x", colors="#526376", labelsize=10, pad=8, length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e6ec", linewidth=0.8)
    ax.axvline(0, color="#4e5966", linewidth=1.1, linestyle=(0, (4, 3)))
    for name in ("top", "left", "right"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color("#c9d2da")
    ax.text(0, 1.22, title, transform=ax.transAxes, size=14.5, weight="bold", color="#172d40")
    ax.text(0, 1.085, subtitle, transform=ax.transAxes, size=10.7, color="#42576a")
    for y, (_, row) in zip([1, 0], rows):
        centre, low, high = (float(row[k]) for k in ("delta", "lower", "upper"))
        ax.errorbar(
            centre,
            y,
            xerr=[[centre - low], [high - centre]],
            fmt="o",
            color=color,
            elinewidth=2.1,
            capsize=5,
            capthick=1.7,
            markersize=8,
            zorder=3,
        )
        ax.annotate(
            f"{signed(centre)}  [{signed(low)}, {signed(high)}]",
            xy=((low + high) / 2, y),
            xytext=(0, 16),
            textcoords="offset points",
            ha="center",
            color=color,
            size=10.7,
            weight="semibold",
            bbox=dict(boxstyle="square,pad=0.20", fc="white", ec="none"),
        )


def main():
    f1 = {r["right_role"]: r for r in read_table("Table4A_paired.csv") if r["family"] == "primary"}
    height = {
        r["wavelength_nm"]: r
        for r in read_table("Table4B.csv")
        if r["role"] == "locked_simple" and r["point"] == "fp130" and r["endpoint"] == "height_error"
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.35))
    fig.subplots_adjust(left=0.106, right=0.974, top=0.736, bottom=0.185, wspace=0.43)
    panel(
        axes[0],
        (-0.02, 0.112),
        [-0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10],
        "A    Macro peak F1",
        "S4_B10 − baseline    ·    97.5% CI    ·    higher is better",
        "#006957",
        [(k, f1[k]) for k in ("B", "B_G")],
    )
    panel(
        axes[1],
        (-0.032, 0.047),
        [-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04],
        "B    Relative peak-height error",
        "Placzek − direct    ·    descriptive 95% CI    ·    lower is better",
        "#8a431b",
        [(k + " nm", height[k]) for k in ("780", "785")],
    )
    fig.text(
        0.105,
        0.032,
        "S4_B10   /   fp130      ·      Paired by mineral species      ·      10,000 bootstrap samples",
        fontsize=10.4,
        color="#546678",
    )
    fig.savefig("paired_effects.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
