"""Shared plot styling for every figure in this repository.

Apply the style once, then plot, so figures are consistent. save_fig writes a JSON
sidecar beside each figure so it can be traced back to the run that made it.

Usage:
    from plot_style import apply_style, save_fig, REGION_COLORS
    apply_style()
    fig, ax = plt.subplots()
    ax.plot(...)
    save_fig(fig, "p3_calibration", config={"run": "ens5", "seed": 0})
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colourblind-safe palette. Use this order for series.
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # purple
    "#E69F00",  # orange
    "#56B4E9",  # sky
    "#F0E442",  # yellow
    "#000000",  # black
]

# Fixed colours for BraTS tumour regions, so every plot reads the same way.
REGION_COLORS = {
    "ET": "#D55E00",  # enhancing tumour
    "TC": "#0072B2",  # tumour core
    "WT": "#009E73",  # whole tumour
}


def apply_style() -> None:
    """Apply the house matplotlib style. Call once before plotting."""
    mpl.rcParams.update(
        {
            "figure.figsize": (6.0, 4.0),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            # Embed TrueType (Type 42) rather than matplotlib's Type 3 default.
            # Type 3 subsets carry no ToUnicode map, so every label in the
            # figure extracts as scrambled characters: axis text is invisible
            # to search and to screen readers, and unusable to anyone copying
            # a number out of the PDF.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Times-compatible text and maths (STIX).
            # Times New Roman is a Microsoft font, so generate FINAL figures locally (Windows) where it
            # exists. Liberation Serif / Nimbus Roman are metric-compatible stand-ins on Linux (BlueBEAR);
            # DejaVu Serif is the last-resort fallback (renders, but is not Times).
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.6,
            # Semi-opaque legend box: keeps the legend readable where it overlaps
            # data or gridlines, instead of letting series lines run through the text.
            "legend.frameon": True,
            "legend.framealpha": 0.85,
            "legend.facecolor": "white",
            "legend.edgecolor": "0.75",
            "legend.fancybox": False,
            "legend.borderpad": 0.45,
            "lines.linewidth": 1.8,
            "image.cmap": "viridis",
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
        }
    )


def save_fig(fig: plt.Figure, name: str, outdir: str = "figures", config: dict | None = None) -> Path:
    """Save a figure as PDF (vector, for print) and PNG (preview).

    Writes a sidecar <name>.json with date and the run config, so any figure can be
    traced back to the run that produced it.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / f"{name}.pdf"
    fig.savefig(pdf_path)
    fig.savefig(out / f"{name}.png")
    sidecar = {"figure": name, "date": date.today().isoformat(), "config": config or {}}
    (out / f"{name}.json").write_text(json.dumps(sidecar, indent=2))
    return pdf_path
