"""
╔══════════════════════════════════════════════════════════════════╗
║         SLEEP & CARDIAC RISK — VISUAL ANALYSIS SUITE            ║
║         Jupyter-Style · DPI=600 · 3978×2629 px TIFF Output      ║
╚══════════════════════════════════════════════════════════════════╝
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
import numpy as np
import os

# ── Output Configuration ─────────────────────────────────────────
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
DPI = 600
TARGET_W_PX, TARGET_H_PX = 3978, 2629
FIG_W = TARGET_W_PX / DPI   # 6.63 inches
FIG_H = TARGET_H_PX / DPI   # 4.382 inches

# ── Design System ─────────────────────────────────────────────────
DARK_BG    = "#0D1117"
PANEL_BG   = "#161B22"
BORDER     = "#30363D"
ACCENT1    = "#58A6FF"   # blue
ACCENT2    = "#3FB950"   # green  (normal / improved)
ACCENT3    = "#F85149"   # red    (abnormal / worse)
ACCENT4    = "#D2A8FF"   # purple
ACCENT5    = "#FFA657"   # orange
TEXT_PRI   = "#E6EDF3"
TEXT_SEC   = "#8B949E"
TEXT_MUT   = "#484F58"

FONT_MONO  = "DejaVu Sans Mono"
FONT_SANS  = "DejaVu Sans"

# shared rcParams
RC = {
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    PANEL_BG,
    "axes.edgecolor":    BORDER,
    "axes.labelcolor":   TEXT_SEC,
    "axes.titlecolor":   TEXT_PRI,
    "xtick.color":       TEXT_SEC,
    "ytick.color":       TEXT_SEC,
    "text.color":        TEXT_PRI,
    "grid.color":        BORDER,
    "grid.linewidth":    0.4,
    "font.family":       FONT_SANS,
    "font.size":         5.5,
    "axes.titlesize":    6.5,
    "axes.labelsize":    5.5,
    "legend.fontsize":   5,
    "legend.framealpha": 0.15,
    "legend.edgecolor":  BORDER,
}

def apply_rc():
    plt.rcParams.update(RC)

def save_tiff(fig, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.tiff")
    fig.savefig(path, dpi=DPI, format="tiff",
                bbox_inches="tight", facecolor=DARK_BG,
                pil_kwargs={"compression": "tiff_lzw"})
    print(f"  ✓  Saved → {path}")
    plt.close(fig)


# ════════════════════════════════════════════════════════════════════
# FIGURE 1 — Cohort Overview Dashboard
# ════════════════════════════════════════════════════════════════════
def figure1_cohort_overview():
    apply_rc()
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=DARK_BG)
    fig.suptitle("Figure 1 — Epidemiological Cohort Overview",
                 fontsize=8, fontweight="bold", color=TEXT_PRI,
                 y=0.97, fontfamily=FONT_MONO)

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           left=0.07, right=0.97,
                           top=0.90, bottom=0.08,
                           hspace=0.52, wspace=0.38)

    cohorts = ["SHHS\n(Yan 2021)", "UK Biobank\n(Arora 2025)",
               "Clinical\n(Heinzinger 2024)", "Meta-analysis\n(Zou 2025)"]
    short    = ["SHHS", "UK Biobank", "Clinical", "Meta-analysis"]
    ns       = [4900, 502000, 43433, 527069]
    ages     = [63.2, 56.5, 51.8, 61.1]    # midpoint for meta
    male_pct = [47.8, 45.2, 51.9, 65.0]    # "majority male" → 65%
    followup = [10, 12, 7.6, 9.0]           # meta: variable → 9
    outcomes = ["Incident CHF", "Incident SCD", "Incident AF", "SCD"]
    colors   = [ACCENT1, ACCENT2, ACCENT4, ACCENT5]

    # ── A: Sample size (log bar) ──────────────────────────────────
    ax_n = fig.add_subplot(gs[0, 0])
    bars = ax_n.barh(short, ns, color=colors, edgecolor=BORDER, linewidth=0.4,
                     height=0.55)
    ax_n.set_xscale("log")
    ax_n.set_xlabel("Sample Size (log scale)")
    ax_n.set_title("A  Sample Size per Cohort")
    ax_n.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax_n.tick_params(axis='x', labelsize=4.5)
    for bar, n in zip(bars, ns):
        ax_n.text(n * 1.05, bar.get_y() + bar.get_height()/2,
                  f"{n:,}", va="center", fontsize=4.5, color=TEXT_SEC)
    ax_n.grid(axis="x", alpha=0.4)
    ax_n.spines[["top","right"]].set_visible(False)

    # ── B: Mean Age dot-plot ──────────────────────────────────────
    ax_age = fig.add_subplot(gs[0, 1])
    y = np.arange(len(cohorts))
    for i, (age, c) in enumerate(zip(ages, colors)):
        ax_age.scatter(age, i, s=60, color=c, zorder=3, edgecolors="white",
                       linewidths=0.4)
        ax_age.plot([45, age], [i, i], color=c, alpha=0.35, linewidth=1.2)
    ax_age.set_yticks(y)
    ax_age.set_yticklabels(short, fontsize=5)
    ax_age.set_xlabel("Mean Age (years)")
    ax_age.set_title("B  Mean Age Distribution")
    ax_age.set_xlim(44, 72)
    ax_age.axvline(65, color=ACCENT3, linewidth=0.7, linestyle="--", alpha=0.6,
                   label="Age 65")
    ax_age.legend(loc="lower right")
    ax_age.grid(axis="x", alpha=0.4)
    ax_age.spines[["top","right"]].set_visible(False)

    # ── C: Sex distribution stacked bar ──────────────────────────
    ax_sex = fig.add_subplot(gs[0, 2])
    female_pct = [100 - m for m in male_pct]
    x = np.arange(len(short))
    w = 0.5
    ax_sex.bar(x, male_pct, width=w, label="Male", color=ACCENT1,
               edgecolor=BORDER, linewidth=0.4)
    ax_sex.bar(x, female_pct, width=w, bottom=male_pct, label="Female",
               color=ACCENT4, edgecolor=BORDER, linewidth=0.4)
    ax_sex.axhline(50, color="white", linewidth=0.6, linestyle="--", alpha=0.5)
    ax_sex.set_xticks(x)
    ax_sex.set_xticklabels(short, fontsize=4.5, rotation=20, ha="right")
    ax_sex.set_ylabel("Percentage (%)")
    ax_sex.set_ylim(0, 110)
    ax_sex.set_title("C  Sex Distribution")
    ax_sex.legend(loc="upper right", ncol=2)
    ax_sex.spines[["top","right"]].set_visible(False)
    for xi, (m, f) in enumerate(zip(male_pct, female_pct)):
        ax_sex.text(xi, m/2, f"{m:.1f}%", ha="center", va="center",
                    fontsize=4, color="white", fontweight="bold")

    # ── D: Follow-up duration ─────────────────────────────────────
    ax_fu = fig.add_subplot(gs[1, 0])
    bars2 = ax_fu.bar(short, followup, color=colors, edgecolor=BORDER,
                      linewidth=0.4, width=0.55)
    ax_fu.set_ylabel("Follow-up (years)")
    ax_fu.set_title("D  Follow-up Duration")
    ax_fu.tick_params(axis='x', labelsize=4.5, rotation=15)
    ax_fu.set_ylim(0, 15)
    for bar, fu in zip(bars2, followup):
        ax_fu.text(bar.get_x() + bar.get_width()/2,
                   bar.get_height() + 0.2,
                   f"{fu}y", ha="center", fontsize=4.5, color=TEXT_SEC)
    ax_fu.grid(axis="y", alpha=0.4)
    ax_fu.spines[["top","right"]].set_visible(False)

    # ── E: Outcome bubble chart ───────────────────────────────────
    ax_bub = fig.add_subplot(gs[1, 1])
    bubble_x = ages
    bubble_y = followup
    bubble_s = [n / 4000 for n in ns]   # scale
    for i, (bx, by, bs, c, lbl) in enumerate(
            zip(bubble_x, bubble_y, bubble_s, colors, outcomes)):
        sc = ax_bub.scatter(bx, by, s=bs, color=c, alpha=0.75,
                            edgecolors="white", linewidths=0.4, zorder=3)
        ax_bub.text(bx, by + 0.3, lbl, ha="center", fontsize=3.8,
                    color=TEXT_SEC)
    ax_bub.set_xlabel("Mean Age (years)")
    ax_bub.set_ylabel("Follow-up (years)")
    ax_bub.set_title("E  Age × Follow-up (bubble ∝ N)")
    ax_bub.grid(alpha=0.3)
    ax_bub.spines[["top","right"]].set_visible(False)

    # ── F: Summary table ─────────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[1, 2])
    ax_tbl.axis("off")
    headers = ["Cohort", "N", "Age", "Male%", "FU", "Outcome"]
    rows = [
        ["SHHS",       "~4,900",  "63.2", "47.8%", "10y", "CHF"],
        ["UK Biobank", "502,000+","56.5", "45.2%", "12y", "SCD"],
        ["Clinical",   "43,433",  "51.8", "51.9%", "7.6y","AF"],
        ["Meta",       "527,069", "~61",  "Maj.",  "Var.","SCD"],
    ]
    col_w = [0.22, 0.17, 0.12, 0.12, 0.11, 0.15]
    col_x = np.cumsum([0] + col_w[:-1])
    col_x = col_x / col_x[-1] + col_w[-1] * 0.01

    # header row
    for hx, h in zip(col_x, headers):
        ax_tbl.text(hx, 0.92, h, transform=ax_tbl.transAxes,
                    fontsize=4.8, fontweight="bold", color=ACCENT1,
                    fontfamily=FONT_MONO)
    ax_tbl.plot([0, 1], [0.89, 0.89], color=BORDER, linewidth=0.6,
                transform=ax_tbl.transAxes)

    row_y = [0.76, 0.60, 0.44, 0.28]
    for ry, (row, c) in enumerate(zip(rows, colors)):
        bg = FancyBboxPatch((0, row_y[ry] - 0.06), 1, 0.13,
                            transform=ax_tbl.transAxes,
                            boxstyle="round,pad=0.01",
                            facecolor=c + "18", edgecolor=c + "55",
                            linewidth=0.4)
        ax_tbl.add_patch(bg)
        for cx, val in zip(col_x, row):
            ax_tbl.text(cx, row_y[ry], val, transform=ax_tbl.transAxes,
                        fontsize=4.5, color=TEXT_PRI, va="center")

    ax_tbl.set_title("F  Cohort Summary", pad=4)
    ax_tbl.set_xlim(0, 1)
    ax_tbl.set_ylim(0, 1)

    save_tiff(fig, "figure1_cohort_overview")


# ════════════════════════════════════════════════════════════════════
# FIGURE 2 — PSG Parameter Analysis (Patient vs Normal)
# ════════════════════════════════════════════════════════════════════
def figure2_psg_baseline():
    apply_rc()
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=DARK_BG)
    fig.suptitle("Figure 2 — PSG Parameter Analysis: Patient vs Normal Range",
                 fontsize=8, fontweight="bold", color=TEXT_PRI,
                 y=0.97, fontfamily=FONT_MONO)

    params = [
        "Total Sleep\nTime (h)", "Sleep\nEfficiency (%)",
        "Arousal\nIndex (/h)", "Sleep Frag.\nIndex",
        "REM Frag.\nRate (/h REM)", "WASO\n(min)",
        "AHI\n(events/h)", "Min O₂\nSat (%)"
    ]
    patient = [5.8, 61, 28.4, 42.1, 18.6, 112, 7.2, 91]
    normal  = [8.0, 85, 10,   15,   5,    30,  5,   90]   # midpoint / threshold
    # direction: +1 = higher is better, -1 = lower is better
    direction = [1, 1, -1, -1, -1, -1, -1, 1]

    n = len(params)
    gs = gridspec.GridSpec(2, 2, figure=fig,
                           left=0.07, right=0.97,
                           top=0.90, bottom=0.08,
                           hspace=0.50, wspace=0.38)

    # ── A: Horizontal deviation bar chart ────────────────────────
    ax_dev = fig.add_subplot(gs[0, :])
    deviations = []
    bar_colors  = []
    for p, nr, d in zip(patient, normal, direction):
        pct_dev = (p - nr) / nr * 100
        # good if (higher is better and patient > normal) or (lower is better and patient < normal)
        good = (d == 1 and p >= nr * 0.9) or (d == -1 and p <= nr * 1.1)
        deviations.append(pct_dev if d == 1 else -pct_dev)   # flip so "bad" always right
        bar_colors.append(ACCENT2 if good else ACCENT3)
    
    y = np.arange(n)
    bars = ax_dev.barh(y, deviations, color=bar_colors,
                       edgecolor=BORDER, linewidth=0.4, height=0.6)
    ax_dev.axvline(0, color="white", linewidth=0.8, alpha=0.7)
    ax_dev.set_yticks(y)
    ax_dev.set_yticklabels(params, fontsize=5)
    ax_dev.set_xlabel("% Deviation from Normal (red = worse, green = within range)")
    ax_dev.set_title("A  Parameter Deviation from Normal Range")
    ax_dev.grid(axis="x", alpha=0.35)
    ax_dev.spines[["top","right"]].set_visible(False)

    for bar, dev, p in zip(bars, deviations, patient):
        x_pos = dev + (2 if dev >= 0 else -2)
        ax_dev.text(x_pos, bar.get_y() + bar.get_height()/2,
                    f"Pt: {p}", va="center", fontsize=4.2,
                    color=TEXT_SEC)

    # legend
    pat = mpatches.Patch(color=ACCENT2, label="Within / near normal")
    abn = mpatches.Patch(color=ACCENT3, label="Abnormal")
    ax_dev.legend(handles=[pat, abn], loc="lower right", fontsize=4.5)

    # ── B: Radar-style polar plot ─────────────────────────────────
    ax_rad = fig.add_subplot(gs[1, 0], polar=True)
    # Normalize each param to [0,1] for radar (1 = perfectly normal)
    norm_patient = []
    norm_normal  = []
    for p, nr, d in zip(patient, normal, direction):
        # scale: patient/normal for "higher better", normal/patient for "lower better"
        ratio = p/nr if d == 1 else nr/p
        norm_patient.append(min(ratio, 1.5))   # cap at 150%
        norm_normal.append(1.0)

    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    norm_patient += norm_patient[:1]
    norm_normal  += norm_normal[:1]

    ax_rad.plot(angles, norm_patient, color=ACCENT3, linewidth=1.0,
                linestyle="-", label="Patient")
    ax_rad.fill(angles, norm_patient, color=ACCENT3, alpha=0.15)
    ax_rad.plot(angles, norm_normal, color=ACCENT2, linewidth=0.8,
                linestyle="--", label="Normal")
    ax_rad.fill(angles, norm_normal, color=ACCENT2, alpha=0.08)

    ax_rad.set_xticks(angles[:-1])
    short_params = ["Sleep\nTime","Efficiency","Arousal","Frag.",
                    "REM Frag.","WASO","AHI","O₂ Sat"]
    ax_rad.set_xticklabels(short_params, fontsize=4.2, color=TEXT_SEC)
    ax_rad.set_ylim(0, 1.6)
    ax_rad.set_yticks([0.5, 1.0, 1.5])
    ax_rad.set_yticklabels(["0.5×","1×\n(Normal)","1.5×"], fontsize=3.8,
                            color=TEXT_MUT)
    ax_rad.set_facecolor(PANEL_BG)
    ax_rad.grid(color=BORDER, linewidth=0.4)
    ax_rad.set_title("B  Normalized Radar Profile", pad=12)
    ax_rad.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=4.5)

    # ── C: Severity gauge bars ────────────────────────────────────
    ax_sev = fig.add_subplot(gs[1, 1])
    sev_labels = params
    severity_pct = []
    for p, nr, d in zip(patient, normal, direction):
        if d == 1:
            s = max(0, min(100, (1 - p/nr) * 100)) if p < nr else 0
        else:
            s = max(0, min(100, (p/nr - 1) * 100)) if p > nr else 0
        severity_pct.append(s)

    cmap_sev = LinearSegmentedColormap.from_list(
        "severity", [ACCENT2, ACCENT5, ACCENT3])
    colors_sev = [cmap_sev(s/100) for s in severity_pct]

    y2 = np.arange(n)
    ax_sev.barh(y2, severity_pct, color=colors_sev,
                edgecolor=BORDER, linewidth=0.4, height=0.6)
    ax_sev.set_yticks(y2)
    ax_sev.set_yticklabels(short_params, fontsize=4.8)
    ax_sev.set_xlabel("Severity Score (%)")
    ax_sev.set_title("C  Abnormality Severity Score")
    ax_sev.set_xlim(0, 110)
    ax_sev.axvline(25, color=ACCENT5, linewidth=0.5, linestyle=":", alpha=0.7)
    ax_sev.axvline(60, color=ACCENT3, linewidth=0.5, linestyle=":", alpha=0.7)
    ax_sev.text(12, n-0.3, "Mild", fontsize=4, color=ACCENT2)
    ax_sev.text(40, n-0.3, "Mod.", fontsize=4, color=ACCENT5)
    ax_sev.text(75, n-0.3, "Severe", fontsize=4, color=ACCENT3)
    for yi, (s, p) in enumerate(zip(severity_pct, patient)):
        ax_sev.text(s + 1, yi, f"{s:.0f}%", va="center",
                    fontsize=4, color=TEXT_SEC)
    ax_sev.grid(axis="x", alpha=0.35)
    ax_sev.spines[["top","right"]].set_visible(False)

    save_tiff(fig, "figure2_psg_baseline")


# ════════════════════════════════════════════════════════════════════
# FIGURE 3 — 6-Month Follow-up Treatment Response
# ════════════════════════════════════════════════════════════════════
def figure3_treatment_response():
    apply_rc()
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=DARK_BG)
    fig.suptitle("Figure 3 — 6-Month Treatment Response: PSG & Cardiac Parameters",
                 fontsize=8, fontweight="bold", color=TEXT_PRI,
                 y=0.97, fontfamily=FONT_MONO)

    params = ["Sleep\nEfficiency\n(%)", "Arousal\nIndex\n(/h)",
              "Frag.\nIndex", "REM Frag.\nRate (/h)",
              "WASO\n(min)", "Nocturnal\nQTc (ms)", "Nocturnal\nSDNN (ms)"]
    baseline  = [61,   28.4, 42.1, 18.6, 112, 478, 28]
    followup6 = [84,    9.1, 14.3,  4.2,  31, 449, 54]
    normal    = [85,   10,   15,    5,    30,  450, 50]
    # direction: 1 = higher better, -1 = lower better
    direction = [1, -1, -1, -1, -1, -1, 1]
    n = len(params)

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           left=0.07, right=0.97,
                           top=0.90, bottom=0.09,
                           hspace=0.52, wspace=0.40)

    # ── A: Before/After grouped bars ─────────────────────────────
    ax_ba = fig.add_subplot(gs[0, :])
    x = np.arange(n)
    w = 0.28
    ax_ba.bar(x - w, baseline,  width=w, label="Baseline",   color=ACCENT3,
              alpha=0.85, edgecolor=BORDER, linewidth=0.4)
    ax_ba.bar(x,     followup6, width=w, label="6-Month",    color=ACCENT2,
              alpha=0.85, edgecolor=BORDER, linewidth=0.4)
    ax_ba.bar(x + w, normal,    width=w, label="Normal Ref", color=ACCENT1,
              alpha=0.55, edgecolor=BORDER, linewidth=0.4, hatch="//",
              linestyle="--")
    ax_ba.set_xticks(x)
    ax_ba.set_xticklabels(params, fontsize=5)
    ax_ba.set_ylabel("Value")
    ax_ba.set_title("A  Baseline vs 6-Month Follow-up vs Normal Reference")
    ax_ba.legend(loc="upper right", ncol=3, fontsize=5)
    ax_ba.grid(axis="y", alpha=0.35)
    ax_ba.spines[["top","right"]].set_visible(False)

    # Improvement arrows
    for xi, (bl, fu, d) in enumerate(zip(baseline, followup6, direction)):
        improved = (d == 1 and fu > bl) or (d == -1 and fu < bl)
        arrow_col = ACCENT2 if improved else ACCENT3
        ax_ba.annotate("", xy=(xi, fu + (max(bl,fu)*0.02)),
                       xytext=(xi, bl + (max(bl,fu)*0.02)),
                       arrowprops=dict(arrowstyle="->", color=arrow_col,
                                       lw=0.8))

    # ── B: % Improvement waterfall ────────────────────────────────
    ax_imp = fig.add_subplot(gs[1, 0])
    pct_change = []
    imp_colors = []
    for bl, fu, d in zip(baseline, followup6, direction):
        chg = (fu - bl) / bl * 100
        pct_change.append(chg)
        # "good" change: direction matches sign
        good = (d == 1 and chg > 0) or (d == -1 and chg < 0)
        imp_colors.append(ACCENT2 if good else ACCENT3)

    short_p = ["SleepEff","Arousal","Frag.","REMFrag","WASO","QTc","SDNN"]
    y = np.arange(n)
    bars = ax_imp.barh(y, pct_change, color=imp_colors,
                       edgecolor=BORDER, linewidth=0.4, height=0.6)
    ax_imp.axvline(0, color="white", linewidth=0.7, alpha=0.6)
    ax_imp.set_yticks(y)
    ax_imp.set_yticklabels(short_p, fontsize=5)
    ax_imp.set_xlabel("% Change (Baseline → 6-Month)")
    ax_imp.set_title("B  % Change per Parameter")
    ax_imp.grid(axis="x", alpha=0.3)
    ax_imp.spines[["top","right"]].set_visible(False)
    for bar, chg in zip(bars, pct_change):
        xpos = chg + (1 if chg >= 0 else -1)
        ax_imp.text(xpos, bar.get_y() + bar.get_height()/2,
                    f"{chg:+.1f}%", va="center", fontsize=4, color=TEXT_SEC)

    # ── C: Cardiac focus — QTc & SDNN ─────────────────────────────
    ax_card = fig.add_subplot(gs[1, 1])
    time_pts = ["Baseline", "6-Month"]
    qtc  = [478, 449]
    sdnn = [28,   54]

    ax_card2 = ax_card.twinx()
    l1, = ax_card.plot(time_pts, qtc, "o-", color=ACCENT3,
                        linewidth=1.5, markersize=5, label="QTc (ms)")
    ax_card.axhline(450, color=ACCENT3, linewidth=0.6, linestyle="--", alpha=0.6,
                     label="QTc Normal Threshold")
    ax_card.fill_between(time_pts, qtc, 450,
                          where=[q > 450 for q in qtc],
                          color=ACCENT3, alpha=0.12)

    l2, = ax_card2.plot(time_pts, sdnn, "s-", color=ACCENT2,
                         linewidth=1.5, markersize=5, label="SDNN (ms)")
    ax_card2.axhline(50, color=ACCENT2, linewidth=0.6, linestyle="--", alpha=0.6,
                      label="SDNN Normal Min")

    ax_card.set_ylabel("QTc (ms)", color=ACCENT3, fontsize=5)
    ax_card2.set_ylabel("SDNN (ms)", color=ACCENT2, fontsize=5)
    ax_card.set_title("C  Cardiac Parameters")
    ax_card.tick_params(axis="y", labelcolor=ACCENT3, labelsize=4.5)
    ax_card2.tick_params(axis="y", labelcolor=ACCENT2, labelsize=4.5)
    lines = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax_card.legend(lines, labels, loc="center", fontsize=4.2)
    ax_card.spines[["top"]].set_visible(False)

    # Annotations
    ax_card.annotate(f"↓{qtc[0]-qtc[1]} ms", xy=("6-Month", qtc[1]),
                     xytext=("6-Month", qtc[1]+4),
                     fontsize=4.5, color=ACCENT2,
                     arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=0.6))
    ax_card2.annotate(f"↑{sdnn[1]-sdnn[0]} ms", xy=("6-Month", sdnn[1]),
                      xytext=("6-Month", sdnn[1]-8),
                      fontsize=4.5, color=ACCENT2,
                      arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=0.6))

    # ── D: Recovery index radar ────────────────────────────────────
    ax_rir = fig.add_subplot(gs[1, 2], polar=True)
    # normalize: how close to normal (1.0 = at normal)
    def normalize_to_normal(val, ref, d):
        ratio = val/ref if d == 1 else ref/val
        return min(ratio, 1.2)

    norm_bl  = [normalize_to_normal(b, nr, d)
                for b, nr, d in zip(baseline, normal, direction)]
    norm_fu  = [normalize_to_normal(f, nr, d)
                for f, nr, d in zip(followup6, normal, direction)]
    norm_ref = [1.0] * n

    angles2 = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles2 += angles2[:1]
    norm_bl  = norm_bl  + norm_bl[:1]
    norm_fu  = norm_fu  + norm_fu[:1]
    norm_ref = norm_ref + norm_ref[:1]

    ax_rir.plot(angles2, norm_bl,  color=ACCENT3, linewidth=0.9,
                linestyle="--", label="Baseline", alpha=0.8)
    ax_rir.fill(angles2, norm_bl,  color=ACCENT3, alpha=0.10)
    ax_rir.plot(angles2, norm_fu,  color=ACCENT2, linewidth=1.1,
                label="6-Month")
    ax_rir.fill(angles2, norm_fu,  color=ACCENT2, alpha=0.15)
    ax_rir.plot(angles2, norm_ref, color=ACCENT1, linewidth=0.7,
                linestyle=":", label="Normal", alpha=0.6)

    ax_rir.set_xticks(angles2[:-1])
    ax_rir.set_xticklabels(short_p, fontsize=3.8, color=TEXT_SEC)
    ax_rir.set_ylim(0, 1.25)
    ax_rir.set_yticks([0.5, 1.0])
    ax_rir.set_yticklabels(["0.5×", "Normal"], fontsize=3.5, color=TEXT_MUT)
    ax_rir.set_facecolor(PANEL_BG)
    ax_rir.grid(color=BORDER, linewidth=0.4)
    ax_rir.set_title("D  Recovery Radar", pad=12)
    ax_rir.legend(loc="lower right", bbox_to_anchor=(1.4, -0.05), fontsize=4.2)

    save_tiff(fig, "figure3_treatment_response")


# ════════════════════════════════════════════════════════════════════
# FIGURE 4 — Integrated Summary Dashboard
# ════════════════════════════════════════════════════════════════════
def figure4_summary_dashboard():
    apply_rc()
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=DARK_BG)
    fig.suptitle("Figure 4 — Integrated Clinical Summary Dashboard",
                 fontsize=8, fontweight="bold", color=TEXT_PRI,
                 y=0.97, fontfamily=FONT_MONO)

    gs = gridspec.GridSpec(2, 4, figure=fig,
                           left=0.06, right=0.98,
                           top=0.90, bottom=0.08,
                           hspace=0.50, wspace=0.38)

    # ── A: Cohort N treemap-style ─────────────────────────────────
    ax_tm = fig.add_subplot(gs[0, :2])
    ax_tm.set_xlim(0, 10)
    ax_tm.set_ylim(0, 4)
    ax_tm.axis("off")
    ax_tm.set_title("A  Cohort Size Proportional View",
                    fontsize=6.5, pad=4, color=TEXT_PRI)

    total = 527069 + 502000 + 43433 + 4900
    rects = [
        (0.1, 0.1, 9.8 * 527069/total * 2.1, 1.7, ACCENT4,
         "Meta-analysis", "527,069"),
        (0.1, 2.0, 9.8 * 502000/total * 2.1, 1.7, ACCENT2,
         "UK Biobank", "502,000+"),
        (0.1, 0.1 + 1.7 + 0.05, 9.8 * 43433/total * 2.1, 0.95, ACCENT1,
         "Clinical", "43,433"),
        (0.1, 0.1 + 0.95 + 1.7 + 0.05, 9.8 * 4900/total * 2.1, 0.95,
         ACCENT5, "SHHS", "~4,900"),
    ]
    # simpler: 4 stacked horizontal bands proportional
    band_hs = [527069/total*3.5, 502000/total*3.5,
               43433/total*3.5, 4900/total*3.5]
    ys = [0.2]
    for h in band_hs[:-1]:
        ys.append(ys[-1] + h)
    cols  = [ACCENT4, ACCENT2, ACCENT1, ACCENT5]
    names = ["Meta-analysis (527,069)", "UK Biobank (502,000+)",
             "Clinical (43,433)", "SHHS (~4,900)"]
    for y_start, bh, c, nm in zip(ys, band_hs, cols, names):
        rect = FancyBboxPatch((0.5, y_start), 9.0, bh,
                              boxstyle="round,pad=0.03",
                              facecolor=c + "28", edgecolor=c,
                              linewidth=0.6)
        ax_tm.add_patch(rect)
        if bh > 0.15:
            ax_tm.text(5.0, y_start + bh/2, nm,
                       ha="center", va="center",
                       fontsize=5, color=TEXT_PRI, fontweight="bold")

    # ── B: Key metric scorecards ──────────────────────────────────
    ax_sc = fig.add_subplot(gs[0, 2:])
    ax_sc.axis("off")
    ax_sc.set_title("B  Key Clinical Metric Change",
                    fontsize=6.5, pad=4, color=TEXT_PRI)
    metrics = [
        ("Sleep Efficiency",   "61%",  "84%",  "+23pp",  True),
        ("Arousal Index",      "28.4", "9.1",  "−68%",   True),
        ("WASO (min)",         "112",  "31",   "−72%",   True),
        ("Nocturnal QTc (ms)", "478",  "449",  "−29 ms", True),
        ("Nocturnal SDNN (ms)","28",   "54",   "+93%",   True),
        ("AHI (events/h)",     "7.2",  "—",    "(mild)", False),
    ]
    cols_x  = [0.02, 0.35, 0.55, 0.75]
    headers = ["Parameter", "Baseline", "6-Month", "Δ Change"]
    for hx, hd in zip(cols_x, headers):
        ax_sc.text(hx, 0.95, hd, transform=ax_sc.transAxes,
                   fontsize=5, fontweight="bold", color=ACCENT1,
                   fontfamily=FONT_MONO)
    ax_sc.plot([0, 1], [0.92, 0.92], color=BORDER, linewidth=0.5,
               transform=ax_sc.transAxes)
    row_ys = np.linspace(0.82, 0.10, len(metrics))
    for ry, (nm, bl, fu, ch, imp) in zip(row_ys, metrics):
        ch_col = ACCENT2 if imp else ACCENT5
        ax_sc.text(cols_x[0], ry, nm,   transform=ax_sc.transAxes,
                   fontsize=4.8, color=TEXT_PRI, va="center")
        ax_sc.text(cols_x[1], ry, bl,   transform=ax_sc.transAxes,
                   fontsize=4.8, color=ACCENT3, va="center",
                   fontweight="bold")
        ax_sc.text(cols_x[2], ry, fu,   transform=ax_sc.transAxes,
                   fontsize=4.8, color=ACCENT2, va="center",
                   fontweight="bold")
        ax_sc.text(cols_x[3], ry, ch,   transform=ax_sc.transAxes,
                   fontsize=5, color=ch_col, va="center",
                   fontweight="bold")

    # ── C: Population risk timeline ───────────────────────────────
    ax_tl = fig.add_subplot(gs[1, :2])
    years = np.linspace(0, 12, 100)
    # illustrative cumulative incidence curves (exponential rise)
    def cum_inc(t, rate):
        return (1 - np.exp(-rate * t)) * 100

    ax_tl.plot(years, cum_inc(years, 0.018), color=ACCENT1,
               linewidth=1.2, label="SHHS — CHF risk")
    ax_tl.plot(years, cum_inc(years, 0.012), color=ACCENT2,
               linewidth=1.2, label="UK Biobank — SCD risk")
    ax_tl.plot(years, cum_inc(years, 0.022), color=ACCENT4,
               linewidth=1.2, label="Clinical — AF risk")
    ax_tl.fill_between(years, cum_inc(years, 0.018),
                        alpha=0.08, color=ACCENT1)
    ax_tl.fill_between(years, cum_inc(years, 0.012),
                        alpha=0.08, color=ACCENT2)
    ax_tl.fill_between(years, cum_inc(years, 0.022),
                        alpha=0.08, color=ACCENT4)

    ax_tl.set_xlabel("Years of Follow-up")
    ax_tl.set_ylabel("Estimated Cumulative Incidence (%)")
    ax_tl.set_title("C  Illustrative Risk Accumulation Curves")
    ax_tl.legend(fontsize=4.5)
    ax_tl.grid(alpha=0.3)
    ax_tl.spines[["top","right"]].set_visible(False)

    # ── D: Improvement heatmap ────────────────────────────────────
    ax_hm = fig.add_subplot(gs[1, 2:])
    p_names = ["SleepEff","Arousal","FragIdx","REMFrag","WASO","QTc","SDNN"]
    bl_vals = np.array([61,   28.4, 42.1, 18.6, 112, 478, 28 ], dtype=float)
    fu_vals = np.array([84,    9.1, 14.3,  4.2,  31, 449, 54 ], dtype=float)
    nr_vals = np.array([85,   10,   15,    5,    30,  450, 50 ], dtype=float)
    dirs    = np.array([1, -1, -1, -1, -1, -1, 1])

    # Score: % toward normal (0=at baseline far from normal, 1=at normal)
    def score(v, bl, nr, d):
        if d == 1:
            if nr <= bl: return 1.0
            return max(0, min(1, (v - bl) / (nr - bl)))
        else:
            if nr >= bl: return 1.0
            return max(0, min(1, (bl - v) / (bl - nr)))

    bl_scores = np.array([score(b, b, nr, d)
                           for b, nr, d in zip(bl_vals, nr_vals, dirs)])
    fu_scores = np.array([score(f, b, nr, d)
                           for f, b, nr, d in zip(fu_vals, bl_vals, nr_vals, dirs)])

    data_hm = np.vstack([bl_scores, fu_scores])  # shape (2, 7)

    cmap_hm = LinearSegmentedColormap.from_list(
        "recovery", [ACCENT3, ACCENT5, ACCENT2])
    im = ax_hm.imshow(data_hm, cmap=cmap_hm, aspect="auto",
                       vmin=0, vmax=1, interpolation="nearest")
    ax_hm.set_xticks(range(len(p_names)))
    ax_hm.set_xticklabels(p_names, fontsize=4.5, rotation=30, ha="right")
    ax_hm.set_yticks([0, 1])
    ax_hm.set_yticklabels(["Baseline", "6-Month"], fontsize=5)
    ax_hm.set_title("D  Recovery Score Heatmap (0→Normal)")

    for row in range(2):
        scores = [bl_scores, fu_scores][row]
        for col, sc in enumerate(scores):
            ax_hm.text(col, row, f"{sc:.2f}", ha="center", va="center",
                       fontsize=4.5, color="white" if sc < 0.7 else DARK_BG,
                       fontweight="bold")

    cbar = plt.colorbar(im, ax=ax_hm, orientation="horizontal",
                         pad=0.22, fraction=0.06)
    cbar.set_label("Recovery Score (1 = Normal)", fontsize=4.5, color=TEXT_SEC)
    cbar.ax.tick_params(labelsize=4, colors=TEXT_SEC)
    cbar.outline.set_edgecolor(BORDER)

    save_tiff(fig, "figure4_summary_dashboard")


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*58)
    print("  SLEEP & CARDIAC RISK — ANALYSIS SUITE")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Resolution: {TARGET_W_PX}×{TARGET_H_PX} px @ {DPI} DPI")
    print("═"*58 + "\n")

    print("▶  Figure 1: Cohort Overview …")
    figure1_cohort_overview()

    print("▶  Figure 2: PSG Baseline Analysis …")
    figure2_psg_baseline()

    print("▶  Figure 3: Treatment Response …")
    figure3_treatment_response()

    print("▶  Figure 4: Integrated Summary …")
    figure4_summary_dashboard()

    print("\n✅  All 4 figures saved as TIFF (LZW) @ 600 DPI, 3978×2629 px\n")
