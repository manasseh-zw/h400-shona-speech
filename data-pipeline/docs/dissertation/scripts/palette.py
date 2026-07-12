"""
Dissertation colour palette — bright scientific style.

Based on the "Bright" palette from Simplified Science Publishing,
adapted for the Shona speech data pipeline figures.

Usage:
    from palette import *
    plt.bar(x, y, color=FEMALE)
"""

# ═══════════════════ Core Palette (Bright Scientific) ═══════════════════

DARK_BLUE = "#003a7d"
MED_BLUE  = "#008dff"
PINK      = "#ff73b6"
PURPLE    = "#c701ff"
GREEN     = "#4ecb8d"
ORANGE    = "#ff9d3a"
YELLOW    = "#f9e858"
RED       = "#d83034"
GRAY      = "#b0b0b0"

# ═══════════════════ Semantic Roles ═══════════════════

FEMALE    = PINK
MALE      = MED_BLUE
UNKNOWN   = GRAY
ACCENT    = ORANGE
HIGHLIGHT = YELLOW
SUCCESS   = GREEN

# ═══════════════════ Pipeline Stages ═══════════════════

STAGE_INGEST    = GRAY       # raw / baseline
STAGE_CLEANED   = ORANGE     # processed, draws attention
STAGE_CLUSTERED = MED_BLUE   # active ML step
STAGE_FINAL     = GREEN      # completed output

STAGE_COLORS = [STAGE_INGEST, STAGE_CLEANED, STAGE_CLUSTERED, STAGE_FINAL]
STAGE_LABELS = ["Ingest", "Cleaned", "Clustered", "Final"]

# ═══════════════════ Categorical (up to 8) ═══════════════════

CATEGORICAL = [MED_BLUE, PINK, ORANGE, GREEN, PURPLE, DARK_BLUE, RED, YELLOW]

# ═══════════════════ Matplotlib Defaults ═══════════════════

def apply_style():
    """Apply shared matplotlib rcParams for dissertation figures."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })
