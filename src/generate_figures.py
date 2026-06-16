"""Generate publication-ready methodology figures for the study."""

from __future__ import annotations

import os
from pathlib import Path
from textwrap import fill

_MPLCONFIGDIR = Path(os.environ.get("MPLCONFIGDIR", "/tmp/matplotlib-cache"))
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPLCONFIGDIR)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "MEFAR_MID22.csv"
FIGURES_DIR = ROOT / "results" / "figures"
BASE_NAME = "figure_3_1_methodology_flowchart"


def _count_observations(csv_path: Path) -> int | None:
    """Return the number of data rows in a CSV, excluding the header."""
    if not csv_path.exists():
        return None

    with csv_path.open("rb") as handle:
        line_count = sum(1 for _ in handle)
    return max(line_count - 1, 0)


def _wrapped(lines: list[str], width: int) -> str:
    return "\n".join(fill(line, width=width) for line in lines)


def _add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#222222",
    fontsize: float = 8.3,
    linewidth: float = 1.1,
    rounding: float = 0.008,
) -> None:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.012,rounding_size={rounding}",
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#111111",
        linespacing=1.24,
    )


def _add_diamond(
    ax: plt.Axes,
    center: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#222222",
    fontsize: float = 8.1,
    linewidth: float = 1.1,
) -> None:
    cx, cy = center
    vertices = [
        (cx, cy + height / 2),
        (cx + width / 2, cy),
        (cx, cy - height / 2),
        (cx - width / 2, cy),
    ]
    diamond = Polygon(
        vertices,
        closed=True,
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        joinstyle="miter",
    )
    ax.add_patch(diamond)
    ax.text(
        cx,
        cy,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#111111",
        linespacing=1.18,
    )


def _add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    rad: float = 0.0,
    color: str = "#262626",
    linewidth: float = 1.15,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=linewidth,
        color=color,
        shrinkA=2,
        shrinkB=2,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arrow)


def build_methodology_flowchart() -> list[Path]:
    """Build and save Figure 3.1 in vector and high-resolution raster forms."""
    observations = _count_observations(DATA_PATH)
    sample_text = "n = 923,298 observations"
    if observations is not None:
        sample_text = f"n = {observations:,} observations"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(figsize=(11.2, 7.2))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")

    colors = {
        "start": "#FFFFFF",
        "data": "#F6F8FA",
        "split": "#FFF7E8",
        "process": "#EEF6F3",
        "methods": "#F3F5FA",
        "model": "#EAF1F8",
        "evaluation": "#F5F2EA",
        "comparison": "#EEF7EA",
        "note": "#F8F8F8",
    }

    _add_box(
        ax,
        (0.035, 0.795),
        0.092,
        0.052,
        "Start",
        facecolor=colors["start"],
        fontsize=8.0,
        rounding=0.025,
    )
    _add_box(
        ax,
        (0.165, 0.735),
        0.172,
        0.172,
        _wrapped(
            [
                "Dataset",
                "MEFAR_MID22.csv",
                sample_text,
            ],
            22,
        ),
        facecolor=colors["data"],
        fontsize=8.2,
        linewidth=1.3,
    )
    _add_diamond(
        ax,
        (0.455, 0.82),
        0.205,
        0.126,
        "k-fold cross-validation\ntrain-test split\n(per fold)",
        facecolor=colors["split"],
        fontsize=7.8,
    )
    _add_box(
        ax,
        (0.603, 0.735),
        0.196,
        0.172,
        _wrapped(
            [
                "Preprocessing",
                "Fit on training fold only",
                "Transform held-out fold with fitted preprocessing",
                "imputation, encoding, scaling",
            ],
            28,
        ),
        facecolor=colors["process"],
        fontsize=7.4,
    )

    methods = [
        "Principal Component Analysis (PCA)",
        "Independent Component Analysis (ICA)",
        "Linear Discriminant Analysis (LDA)",
        "Nonlinear Principal Component Analysis (NPCA)",
        "Kernel Principal Component Analysis (KPCA)",
        "Neighborhood Components Analysis (NCA)",
    ]
    method_text = "Dimensionality-reduction candidates\n" + "\n".join(
        f"{idx}. {method}" for idx, method in enumerate(methods, start=1)
    ) + "\nKPCA and NCA: controlled subsets"
    _add_box(
        ax,
        (0.055, 0.335),
        0.405,
        0.31,
        method_text,
        facecolor=colors["methods"],
        fontsize=7.7,
        linewidth=1.2,
    )
    _add_box(
        ax,
        (0.535, 0.435),
        0.222,
        0.155,
        _wrapped(
            [
                "Fold-wise feature reduction",
                "Fit selected method on training fold",
                "Transform held-out fold with fitted method",
                "LDA and NCA use training labels only",
            ],
            28,
        ),
        facecolor=colors["process"],
        fontsize=7.25,
    )
    _add_box(
        ax,
        (0.805, 0.452),
        0.155,
        0.12,
        "Random Forest\nclassifier",
        facecolor=colors["model"],
        fontsize=8.3,
        rounding=0.02,
    )
    _add_box(
        ax,
        (0.755, 0.19),
        0.22,
        0.19,
        _wrapped(
            [
                "Performance evaluation",
                "confusion matrix",
                "accuracy, precision, recall",
                "F1-score",
                "Matthews correlation coefficient (MCC)",
            ],
            28,
        ),
        facecolor=colors["evaluation"],
        fontsize=7.5,
    )
    _add_box(
        ax,
        (0.235, 0.125),
        0.42,
        0.18,
        _wrapped(
            [
                "Comparison of DR-RF pipelines",
                "Full: PCA-RF, ICA-RF, LDA-RF, NPCA-RF",
                "Controlled subsets: KPCA-RF, NCA-RF",
                "Identify the best-performing dimensionality-reduction method",
            ],
            48,
        ),
        facecolor=colors["comparison"],
        fontsize=7.8,
    )
    _add_box(
        ax,
        (0.105, 0.06),
        0.79,
        0.058,
        _wrapped(
            [
                "Leakage control: train-test splitting precedes preprocessing, dimensionality reduction, and model fitting in every cross-validation fold. KPCA and NCA use saved stratified subset indices."
            ],
            118,
        ),
        facecolor=colors["note"],
        fontsize=7.4,
        linewidth=0.8,
        rounding=0.006,
    )

    _add_arrow(ax, (0.128, 0.821), (0.164, 0.821))
    _add_arrow(ax, (0.338, 0.821), (0.352, 0.821))
    _add_arrow(ax, (0.558, 0.821), (0.602, 0.821))
    _add_arrow(ax, (0.702, 0.734), (0.67, 0.593), rad=-0.08)
    _add_arrow(ax, (0.46, 0.49), (0.534, 0.513))
    _add_arrow(ax, (0.758, 0.513), (0.804, 0.513))
    _add_arrow(ax, (0.882, 0.452), (0.866, 0.382))
    _add_arrow(ax, (0.755, 0.25), (0.657, 0.215))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = [
        FIGURES_DIR / f"{BASE_NAME}.pdf",
        FIGURES_DIR / f"{BASE_NAME}.svg",
        FIGURES_DIR / f"{BASE_NAME}.png",
    ]
    for path in output_paths:
        save_kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if path.suffix == ".png":
            save_kwargs["dpi"] = 600
        fig.savefig(path, **save_kwargs)

    plt.close(fig)
    return output_paths


def main() -> None:
    paths = build_methodology_flowchart()
    for path in paths:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
