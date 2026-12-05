"""Visualisation theme, palette, and export utilities for EDA."""
import logging
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns

from src.config import ROOT

logger = logging.getLogger(__name__)

FIG_DIR: Path = ROOT / "reports" / "figures" / "eda"
PNG_EXPORT_TIMEOUT: int = 60
_KALEIDO_AVAILABLE: bool = True
PALETTE = [
    "#1F77B4",  # Blue
    "#FF7F0E",  # Orange
    "#2CA02C",  # Green
    "#D62728",  # Red
    "#9467BD",  # Purple
    "#8C564B",  # Brown
    "#17BECF",  # Cyan
    "#7F7F7F",  # Grey
]


def set_style() -> None:
    """Configure unified Matplotlib, Seaborn, and Plotly aesthetic templates."""
    sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)
    plt.rcParams.update({
        "figure.figsize": (11, 5),
        "figure.dpi": 110,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
    })

    pio.templates["retail"] = go.layout.Template(
        layout=dict(
            font=dict(family="Inter, Arial, sans-serif", size=13),
            colorway=PALETTE,
            margin=dict(l=60, r=30, t=70, b=50),
            title=dict(x=0.02, xanchor="left"),
            hovermode="x unified",
        )
    )
    pio.templates.default = "plotly_white+retail"


def save_fig(fig, name: str, width: int = 1100, height: int = 520) -> None:
    """Export Plotly or Matplotlib figures as static PNG and interactive HTML."""
    global _KALEIDO_AVAILABLE
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(fig, go.Figure):
        html_path = FIG_DIR / f"{name}.html"
        png_path = FIG_DIR / f"{name}.png"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        if not _KALEIDO_AVAILABLE:
            return
        try:
            cmd = [
                sys.executable,
                "-c",
                f"import plotly.io as pio, sys; "
                f"fig = pio.from_json(sys.stdin.read()); "
                f"fig.write_image(r'{png_path}', width={width}, height={height}, scale=2)"
            ]
            res = subprocess.run(
                cmd,
                input=fig.to_json(),
                text=True,
                timeout=PNG_EXPORT_TIMEOUT,
                capture_output=True,
            )
            if res.returncode != 0:
                logger.warning("PNG export subprocess failed for %s: %s", name, res.stderr.strip()[:200])
        except subprocess.TimeoutExpired:
            logger.warning(
                "PNG export timed out (%ds) for %s. Disabling Kaleido PNG export for subsequent figures; HTML retained.",
                PNG_EXPORT_TIMEOUT,
                name,
            )
            _KALEIDO_AVAILABLE = False
        except Exception as e:
            logger.warning("Kaleido export failed for %s (%s). Falling back to HTML.", name, e)
            _KALEIDO_AVAILABLE = False
    elif hasattr(fig, "savefig"):
        png_path = FIG_DIR / f"{name}.png"
        fig.savefig(str(png_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
