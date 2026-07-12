"""
Generate dissertation figures from pipeline audit reports.

Reads JSON reports from ../../reports/ and writes PNGs to ../figures/.

Usage (from repo root):
    python docs/dissertation/scripts/generate_figures.py
"""

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from palette import (  # noqa: E402
    FEMALE, MALE, UNKNOWN, ACCENT, YELLOW, PURPLE, GREEN,
    STAGE_COLORS, STAGE_LABELS, apply_style,
)

REPORTS_DIR = SCRIPT_DIR.parent.parent.parent / "reports"
FIGURES_DIR = SCRIPT_DIR.parent / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
apply_style()

# ═══════════════════ Load Reports ═══════════════════

def load_json(name):
    path = REPORTS_DIR / name
    if not path.exists():
        print(f"  ⚠  Missing: {path}")
        return None
    with open(path) as f:
        return json.load(f)

ingest          = load_json("01_ingest_audit.json")
annotate        = load_json("annotate_metadata_audit.json")
speaker_analysis = load_json("speaker_analysis.json")
pre_class       = load_json("pre_classification_audit.json")
relabel         = load_json("speaker_relabel_audit.json")
rebuild         = load_json("rebuild_annotated_audit.json")

# ═══════════════════ Figure 5.2: Speaker Relabelling Summary ═══════════════════

def fig_speaker_relabel_summary():
    """Bar chart comparing pipeline stages: speakers, clips, hours."""
    if not all([ingest, pre_class, relabel, rebuild]):
        print("  Skipping fig_speaker_relabel_summary — missing reports")
        return

    stages = ["Ingest", "Cleaned", "Clustered", "Final"]

    speakers = [
        ingest["speakers"]["total"],            # 168
        pre_class["unique_speakers"],            # 133
        relabel["clusters"]["count"],            # 46
        rebuild["unique_speakers"],              # 46
    ]
    clips = [
        ingest["total_rows"],                    # 17585
        pre_class["total_clips"],                # 16980
        relabel["total_clips"],                  # 16980
        rebuild["final_clips"],                  # 15239
    ]
    hours = [
        None,                                    # not recorded at ingest
        pre_class["total_hours"],                # 86.2
        None,                                    # same dataset, pre-noise-drop
        rebuild["total_hours"],                  # 78.5
    ]

    stage_colors = STAGE_COLORS

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Speakers
    bars = axes[0].bar(stages, speakers, color=stage_colors, edgecolor="white", linewidth=0.8, width=0.6)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Speakers / Clusters")
    axes[0].set_ylim(0, max(speakers) * 1.18)
    for bar, val in zip(bars, speakers):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                     str(val), ha="center", va="bottom", fontweight="bold", fontsize=11)

    # Clips
    bars = axes[1].bar(stages, clips, color=stage_colors, edgecolor="white", linewidth=0.8, width=0.6)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Total Clips")
    axes[1].set_ylim(0, max(clips) * 1.15)
    axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k" if x >= 1000 else f"{x:.0f}"))
    for bar, val in zip(bars, clips):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 150,
                     f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    # Hours
    hours_display = [h if h is not None else 0 for h in hours]
    bars = axes[2].bar(stages, hours_display, color=stage_colors, edgecolor="white", linewidth=0.8, width=0.6)
    axes[2].set_ylabel("Hours")
    axes[2].set_title("Audio Hours")
    axes[2].set_ylim(0, max(h for h in hours if h is not None) * 1.18)
    for bar, val in zip(bars, hours):
        if val is not None:
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                         f"{val:.1f}h", ha="center", va="bottom", fontweight="bold", fontsize=11)
        else:
            axes[2].text(bar.get_x() + bar.get_width()/2, 1.5, "—",
                         ha="center", va="bottom", fontsize=11, color="#999")

    fig.suptitle("Pipeline Data Attrition Across Stages", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIGURES_DIR / "fig_5_2_speaker_relabel_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Graph 5.1: Before-and-After Gender Distribution ═══════════════════

def graph_gender_distribution():
    """Side-by-side gender distribution: raw ingest → normalised → post-classification → final."""
    if not all([ingest, annotate, relabel, rebuild]):
        print("  Skipping graph_gender_distribution — missing reports")
        return

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))

    # (a) Raw ingest — shows the contamination (4 inconsistent labels)
    raw = ingest["gender_distribution"]
    labels_a = list(raw.keys())
    vals_a   = list(raw.values())
    colors_a = [FEMALE if "emale" in l else MALE for l in labels_a]
    bars = axes[0].bar(labels_a, vals_a, color=colors_a, edgecolor="white")
    axes[0].set_title("(a) Raw Ingest\n(Contaminated Labels)")
    axes[0].set_ylabel("Clips")
    for bar, val in zip(bars, vals_a):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                     f"{val:,}", ha="center", va="bottom", fontsize=9)

    # (b) After metadata normalisation (case-folded to 2 labels)
    norm = annotate["gender"]["after"]
    labels_b = list(norm.keys())
    vals_b   = list(norm.values())
    colors_b = [FEMALE if l == "Female" else MALE for l in labels_b]
    bars = axes[1].bar(labels_b, vals_b, color=colors_b, edgecolor="white")
    axes[1].set_title("(b) Normalised\n(Case-Folded)")
    for bar, val in zip(bars, vals_b):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                     f"{val:,}", ha="center", va="bottom", fontsize=9)

    # (c) Post-classification (ECAPA + LogReg predicted)
    pred = relabel["gender_distribution_predicted"]
    labels_c = ["Female", "Male", "Unknown"]
    vals_c   = [pred.get(l, 0) for l in labels_c]
    colors_c = [FEMALE, MALE, UNKNOWN]
    bars = axes[2].bar(labels_c, vals_c, color=colors_c, edgecolor="white")
    axes[2].set_title("(c) Post-Classification\n(ECAPA + LogReg)")
    for bar, val in zip(bars, vals_c):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                     f"{val:,}", ha="center", va="bottom", fontsize=9)

    # (d) Final dataset (after noise drop)
    final = rebuild["gender_distribution"]
    labels_d = ["Female", "Male", "Unknown"]
    vals_d   = [final.get(l, 0) for l in labels_d]
    bars = axes[3].bar(labels_d, vals_d, color=colors_c, edgecolor="white")
    axes[3].set_title("(d) Final Dataset\n(Noise Dropped)")
    for bar, val in zip(bars, vals_d):
        axes[3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                     f"{val:,}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Gender Distribution Across Pipeline Stages", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIGURES_DIR / "graph_5_1_gender_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Bonus: Noise Rescue Breakdown ═══════════════════

def fig_noise_rescue():
    """Pie chart showing the HDBSCAN noise-point rescue outcome."""
    if not relabel:
        print("  Skipping fig_noise_rescue — missing reports")
        return

    c = relabel["clusters"]
    clustered  = c["count"]
    rescued    = c["rescued_clips"]
    noise_left = c["noise_after_rescue"]
    assigned   = relabel["total_clips"] - c["noise_before_rescue"]

    labels = [
        f"Directly clustered\n({assigned:,})",
        f"Rescued from noise\n({rescued:,})",
        f"Remaining noise\n({noise_left:,})",
    ]
    sizes  = [assigned, rescued, noise_left]
    colors = [MALE, YELLOW, UNKNOWN]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=140, textprops={"fontsize": 10},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title("HDBSCAN Clustering Outcome\n(16,980 clips)", fontweight="bold", fontsize=13)

    out = FIGURES_DIR / "fig_noise_rescue_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Bonus: Speaker Long-Tail Distribution ═══════════════════

def fig_speaker_long_tail():
    """Bar chart of clip-count histogram showing the long tail of low-contribution speakers."""
    if not speaker_analysis:
        print("  Skipping fig_speaker_long_tail — missing reports")
        return

    buckets = speaker_analysis["clip_count_histogram"]

    labels = [b["bucket"] for b in buckets]
    speaker_counts = [b["speaker_count"] for b in buckets]
    clip_counts    = [b["clip_count"] for b in buckets]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(9, 5))

    bars1 = ax1.bar(x - width/2, speaker_counts, width, label="Speakers", color=MALE, edgecolor="white")
    ax1.set_xlabel("Clips per Speaker")
    ax1.set_ylabel("Number of Speakers", color=MALE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, clip_counts, width, label="Total Clips", color=ACCENT, edgecolor="white")
    ax2.set_ylabel("Total Clips", color=ACCENT)

    for bar, val in zip(bars1, speaker_counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(val), ha="center", va="bottom", fontsize=9, fontweight="bold", color=MALE)
    for bar, val in zip(bars2, clip_counts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ACCENT)

    fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.95))
    ax1.set_title("Speaker Contribution Distribution (Long-Tail)", fontweight="bold", fontsize=13)
    plt.tight_layout()

    out = FIGURES_DIR / "fig_speaker_long_tail.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Radar: Before vs After Pipeline Metrics ═══════════════════

def fig_radar_before_after():
    """Radar chart overlaying pre- and post-classification metrics on the same web."""
    if not all([ingest, pre_class, relabel, rebuild]):
        print("  Skipping fig_radar_before_after — missing reports")
        return

    # Dimensions (all normalised to 0-1 for the radar)
    labels = [
        "Speakers",
        "Total Clips",
        "Audio Hours",
        "Gender\nBalance",
        "Noise-Free\nRate",
    ]

    # Before values (raw)
    before_speakers = ingest["speakers"]["total"]        # 168
    before_clips    = ingest["total_rows"]               # 17585
    before_hours    = pre_class["total_hours"]            # 86.2
    # Gender balance = 1 - abs(female_frac - 0.5)*2  (perfect balance = 1.0)
    before_f = ingest["gender_distribution"].get("Female", 0) + ingest["gender_distribution"].get("female", 0)
    before_m = ingest["gender_distribution"].get("Male", 0) + ingest["gender_distribution"].get("male", 0)
    before_total_g = before_f + before_m
    before_balance = 1.0 - abs(before_f / before_total_g - 0.5) * 2 if before_total_g else 0
    before_noise_free = 1.0  # no noise concept pre-classification

    # After values (raw)
    after_speakers   = rebuild["unique_speakers"]        # 46
    after_clips      = rebuild["final_clips"]            # 15239
    after_hours      = rebuild["total_hours"]             # 78.5
    after_f = rebuild["gender_distribution"].get("Female", 0)
    after_m = rebuild["gender_distribution"].get("Male", 0)
    after_total_g = after_f + after_m
    after_balance = 1.0 - abs(after_f / after_total_g - 0.5) * 2 if after_total_g else 0
    after_noise_free = 1.0 - relabel["clusters"]["noise_rate_after_rescue"]

    # Normalise each dimension to [0, 1] using the max of before/after
    raw_before = [before_speakers, before_clips, before_hours, before_balance, before_noise_free]
    raw_after  = [after_speakers, after_clips, after_hours, after_balance, after_noise_free]

    maxes = [max(b, a) if max(b, a) > 0 else 1 for b, a in zip(raw_before, raw_after)]
    norm_before = [b / m for b, m in zip(raw_before, maxes)]
    norm_after  = [a / m for a, m in zip(raw_after, maxes)]

    # Radar plot
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    norm_before += norm_before[:1]
    norm_after  += norm_after[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    ax.fill(angles, norm_before, alpha=0.15, color=UNKNOWN)
    ax.plot(angles, norm_before, color=UNKNOWN, linewidth=2, label="Before (Source)")

    ax.fill(angles, norm_after, alpha=0.20, color=MALE)
    ax.plot(angles, norm_after, color=MALE, linewidth=2, label="After (Classified)")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8, color="#666")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.set_title("Before vs After Classification", fontweight="bold", fontsize=13, pad=20)

    out = FIGURES_DIR / "fig_radar_before_after.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Nested Donut: Gender Shift ═══════════════════

def fig_nested_donut_gender():
    """Nested donut — inner ring = source gender, outer ring = classified gender."""
    if not all([annotate, rebuild]):
        print("  Skipping fig_nested_donut_gender — missing reports")
        return

    # Inner ring: source labels (after case-folding)
    src = annotate["gender"]["after"]
    inner_labels = list(src.keys())
    inner_vals   = list(src.values())
    inner_colors = [FEMALE if l == "Female" else MALE for l in inner_labels]

    # Outer ring: final classified
    fin = rebuild["gender_distribution"]
    outer_labels = ["Female", "Male", "Unknown"]
    outer_vals   = [fin.get(l, 0) for l in outer_labels]
    outer_colors = [FEMALE, MALE, UNKNOWN]

    fig, ax = plt.subplots(figsize=(7, 7))

    # Outer ring (classified)
    wedges_out, texts_out, auto_out = ax.pie(
        outer_vals, labels=outer_labels, colors=outer_colors,
        radius=1.0, startangle=90, autopct="%1.1f%%",
        pctdistance=0.82,
        wedgeprops=dict(width=0.32, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=10),
    )
    for t in auto_out:
        t.set_fontsize(9)
        t.set_fontweight("bold")

    # Inner ring (source)
    wedges_in, texts_in, auto_in = ax.pie(
        inner_vals, labels=None, colors=inner_colors,
        radius=0.65, startangle=90, autopct="%1.1f%%",
        pctdistance=0.72,
        wedgeprops=dict(width=0.30, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=9),
    )
    for t in auto_in:
        t.set_fontsize(8)

    # Centre label
    ax.text(0, 0, "Gender\nShift", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#333")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=FEMALE, label="Female"),
        Patch(facecolor=MALE,   label="Male"),
        Patch(facecolor=UNKNOWN, label="Unknown"),
        Patch(facecolor="white", edgecolor="#ccc", label="Inner = Source"),
        Patch(facecolor="white", edgecolor="#ccc", label="Outer = Classified"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              bbox_to_anchor=(1.15, -0.05), fontsize=9)

    ax.set_title("Gender Distribution: Source → Classified",
                 fontweight="bold", fontsize=14, pad=18)

    out = FIGURES_DIR / "fig_nested_donut_gender.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Polar Bar: Cluster Gender Breakdown ═══════════════════

def fig_polar_cluster_gender():
    """Polar bar chart showing cluster counts by gender category."""
    if not relabel:
        print("  Skipping fig_polar_cluster_gender — missing reports")
        return

    cgd = relabel["cluster_gender_distribution"]
    categories = ["Female", "Male", "Unknown"]
    counts     = [cgd.get(c, 0) for c in categories]
    colors     = [FEMALE, MALE, UNKNOWN]

    # Also show clip counts for context
    gpd = relabel["gender_distribution_predicted"]
    clip_counts = [gpd.get(c, 0) for c in categories]

    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    width  = 2 * np.pi / n * 0.7

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5),
                                    subplot_kw=dict(polar=True))

    # Left: clusters per gender
    bars1 = ax1.bar(angles, counts, width=width, color=colors,
                    edgecolor="white", linewidth=1.5, alpha=0.9)
    ax1.set_xticks(angles)
    ax1.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax1.set_title("Clusters per Gender", fontweight="bold", fontsize=13, pad=20)
    ax1.set_ylim(0, max(counts) * 1.25)
    for angle, count, bar in zip(angles, counts, bars1):
        ax1.text(angle, count + max(counts) * 0.06, str(count),
                 ha="center", va="bottom", fontweight="bold", fontsize=12)

    # Right: clips per predicted gender
    bars2 = ax2.bar(angles, clip_counts, width=width, color=colors,
                    edgecolor="white", linewidth=1.5, alpha=0.9)
    ax2.set_xticks(angles)
    ax2.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax2.set_title("Clips per Gender", fontweight="bold", fontsize=13, pad=20)
    ax2.set_ylim(0, max(clip_counts) * 1.25)
    for angle, count, bar in zip(angles, clip_counts, bars2):
        ax2.text(angle, count + max(clip_counts) * 0.06, f"{count:,}",
                 ha="center", va="bottom", fontweight="bold", fontsize=11)

    fig.suptitle("Speaker Cluster & Clip Distribution by Gender",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    out = FIGURES_DIR / "fig_polar_cluster_gender.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✅ {out.name}")


# ═══════════════════ Main ═══════════════════

if __name__ == "__main__":
    print(f"Reports: {REPORTS_DIR}")
    print(f"Output:  {FIGURES_DIR}\n")

    fig_speaker_relabel_summary()
    graph_gender_distribution()
    fig_noise_rescue()
    fig_speaker_long_tail()
    fig_radar_before_after()
    fig_nested_donut_gender()
    fig_polar_cluster_gender()

    print(f"\nDone. Figures saved to {FIGURES_DIR}")
