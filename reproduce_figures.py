"""Rebuild Figures 2, 3, 4, 5, and S1 for the study from aggregate tables."""
from __future__ import annotations


from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TAB_DIR = ROOT / "data"
EXPORT_DIR = ROOT / "plots"
WP06B_DIR = TAB_DIR
WP10_DIR = ROOT / "run"

BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
AMBER = "#E69F00"
RED = "#C81E1E"
PURPLE = "#7C3AED"
SLATE = "#64748B"
INK = "#0F172A"
GRID_COL = "#CBD5E1"


def set_bmc_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def panel_header(ax, letter: str, title: str, x_letter: float = -0.04, y_pos: float = 1.055) -> None:
    ax.text(x_letter, y_pos, letter, transform=ax.transAxes,
            fontsize=13.5, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(x_letter + 0.055, y_pos + 0.003, title, transform=ax.transAxes,
            fontsize=10.3, fontweight="bold", color=INK, ha="left", va="bottom")


def save_all_formats(fig: plt.Figure, stem: str) -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = EXPORT_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08)
    print(stem)
    plt.close(fig)


def build_figure_2() -> None:
    df_t1 = pd.read_csv(WP06B_DIR / "type1_error_calibration.csv")
    df_pow = pd.read_csv(WP06B_DIR / "power_results.csv")
    df_mul = pd.read_csv(WP06B_DIR / "multiplicity_calibration.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.45))

    methods = ["Paired_DeLong", "Boot_Simple", "Boot_Stratified", "Legacy_Stage16_LatentRho"]
    m_lbls = [
        "Paired\nDeLong",
        "Simple\nbootstrap",
        "Stratified\nbootstrap",
        "Latent-correlation\nplug-in\napproximation",
    ]
    cols = [BLUE, TEAL, PURPLE, RED]
    bp_data = [df_t1.loc[df_t1["Method"] == m, "Reject_Rate"].to_numpy() for m in methods]
    bp = ax1.boxplot(bp_data, patch_artist=True, widths=0.50,
                     medianprops=dict(color=INK, linewidth=1.4),
                     whiskerprops=dict(color="#475569", linewidth=1.0),
                     capprops=dict(color="#475569", linewidth=1.0))
    for p, c in zip(bp["boxes"], cols):
        p.set_facecolor(c)
        p.set_alpha(0.78)
        p.set_edgecolor("#334155")
        p.set_linewidth(0.9)
    ax1.axhline(0.05, color=INK, ls="--", lw=1.2, label="Nominal α = 0.05")
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xticklabels(m_lbls, fontsize=8.0)
    ax1.set_ylim(0.025, 0.085)
    ax1.set_ylabel("Empirical Type I error (48 null cells × 5,000)")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax1, "a", "Fixed-score null Type I error calibration")

    sub_p = df_pow[(df_pow["Method"] == "Paired_DeLong") & (df_pow["Prevalence"] == 0.5) & (df_pow["AUC_A"] == 0.75)]
    for rho, ls in [(0.6, "-"), (0.9, "--")]:
        for dt, col, mk in [(0.03, RED, "o"), (0.06, ORANGE, "s"), (0.10, TEAL, "^")]:
            s_cur = sub_p[(sub_p["Rho"] == rho) & (sub_p["Delta_True"] == dt)].sort_values("N")
            ax2.plot(s_cur["N"], s_cur["Reject_Rate"], color=col, ls=ls, marker=mk, lw=1.8, markersize=5.2,
                     label=f"Δ = {dt:.2f}, ρ = {rho:.2f}")
    ax2.axhline(0.80, color=INK, ls=":", lw=1.3, label="80% power target")
    ax2.set_xlabel("Sample size $N$ (prevalence = 0.50, $\\mathrm{AUC}_A = 0.75$)")
    ax2.set_ylabel("Paired DeLong statistical power")
    ax2.set_ylim(0.0, 1.06)
    ax2.set_xticks([100, 200, 300, 400, 500, 600])
    ax2.legend(fontsize=7.3, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18),
               columnspacing=1.0, handletextpad=0.5)
    ax2.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax2, "b", "Small-sample paired power boundaries")

    sub_m = df_mul[(df_mul["N"] == 200) & (df_mul["WithinClass_Rho"] == 0.6) & (df_mul["Scenario"] == "global_null") & (df_mul["Method"] == "Paired_DeLong")]
    ms = [1, 6, 30]
    xm = np.arange(len(ms))
    bw = 0.25
    for i, (proc, col, lbl) in enumerate([
        ("Uncorrected", RED, "DeLong + Uncorrected"),
        ("BH", AMBER, "DeLong + BH"),
        ("Holm", BLUE, "DeLong + Holm"),
    ]):
        vals = [float(sub_m.loc[(sub_m["Family_Size_m"] == mval) & (sub_m["Multiplicity_Procedure"] == proc), "FWER"].iloc[0]) for mval in ms]
        bars = ax3.bar(xm + (i - 1) * bw, vals, width=bw, color=col, alpha=0.88, edgecolor="#334155", linewidth=0.5, label=lbl)
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax3.axhline(0.05, color=INK, ls="--", lw=1.2, label="Target FWER = 0.05")
    ax3.set_xticks(xm)
    ax3.set_xticklabels([f"m = {m}" for m in ms])
    ax3.set_xlabel("Number of correlated tests (m)")
    ax3.set_ylabel("Family-wise error rate (N = 200, ρ = 0.60)")
    ax3.set_ylim(0.0, 0.78)
    ax3.legend(fontsize=7.8, loc="upper left")
    ax3.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax3, "c", "Correlated family multiplicity control")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.25, wspace=0.28)
    save_all_formats(fig, "Figure_2_BMC_Final")


def build_figure_3() -> None:
    df_cov = pd.read_csv(WP06B_DIR / "bootstrap_component_comparison.csv")
    df_ano = pd.read_csv(WP06B_DIR / "crossed_variance_anova_50k.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.45))

    sub_null = df_cov[
        (df_cov["Prevalence"] == 0.5)
        & (df_cov["Corr_Mode"] == "mod_0.6")
        & (df_cov["Delta_Target"] == 0.0)
        & (~df_cov["Asym_Complexity"])
    ]
    for mk, col, ls, lbl in [
        ("T0E1_Boot_TestOnly", RED, "--", "T0E1 Boot (Test-only)"),
        ("T0E1_DeLong_TestOnly", AMBER, "-.", "T0E1 DeLong (Test-only)"),
        ("T1E0_RefitTrain_FixedPop", PURPLE, ":", "T1E0 Train-refit only"),
        ("T1E1_Crossed_TrainBoot_TestBoot", TEAL, "-", "T1E1 Crossed (≥ 96.8%)"),
    ]:
        s = sub_null[sub_null["Method"] == mk].sort_values("N")
        ax1.plot(s["N"], s["Alg_CI95_Coverage"], color=col, ls=ls, marker="o", lw=2.1, markersize=5.2, label=lbl)
    ax1.axhline(0.95, color=INK, ls="--", lw=1.2, label="Nominal 95% target")
    ax1.set_xlabel("N (moderate correlation, prevalence 0.50)")
    ax1.set_ylabel("Algorithm-level 95% CI coverage")
    ax1.set_ylim(0.862, 1.005)
    ax1.set_xticks([100, 200, 300, 400, 500, 600])
    ax1.legend(fontsize=7.4, loc="lower right", ncol=2, columnspacing=0.7, handlelength=1.6)
    ax1.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax1, "a", "Symmetric null: coverage")

    s1 = df_ano[df_ano["Scenario"] == "S1_N100_Asym_Null"]
    targets_b = ["Simple_ModelA_p4", "Complex_ModelB_p18"]
    xb = np.arange(2)
    tr_b = [float(s1.loc[s1["Target_Metric"] == t, "Pct_Train"].iloc[0]) for t in targets_b]
    te_b = [float(s1.loc[s1["Target_Metric"] == t, "Pct_Test"].iloc[0]) for t in targets_b]
    in_b = [float(s1.loc[s1["Target_Metric"] == t, "Pct_Int_Resid"].iloc[0]) for t in targets_b]

    ax2.bar(xb, tr_b, width=0.46, color=BLUE, label="Training variance (%)")
    ax2.bar(xb, te_b, width=0.46, bottom=tr_b, color=TEAL, label="Test-sampling variance (%)")
    ax2.bar(xb, in_b, width=0.46, bottom=[a + b for a, b in zip(tr_b, te_b)], color=ORANGE, label="Coupled + residual variance (%)")
    for idx_i, (a, b, c) in enumerate(zip(tr_b, te_b, in_b)):
        ax2.text(idx_i, a / 2, f"{a:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        ax2.text(idx_i, a + b / 2, f"{b:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        ax2.text(idx_i, a + b + c / 2, f"{c:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Simple (p = 4)\nAUC = 0.682", "Complex (p = 18)\nAUC = 0.630"])
    ax2.set_xlabel("Model predictor dimensionality (p)")
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Variance share (%) in 50k crossed ANOVA")
    ax2.legend(fontsize=7.5, loc="upper right")
    ax2.grid(axis="y", color=GRID_COL, alpha=0.35, lw=0.7)
    panel_header(ax2, "b", "Complexity shifts variance (N = 100)")

    sc_c = ["S2_N200_Asym_Null", "S3_N200_Asym_Alt06", "S4_N600_Asym_Alt06"]
    xc = np.arange(3)
    pair_df = df_ano[df_ano["Target_Metric"] == "Pairwise_Delta_BminusA"]
    tr_c = [float(pair_df.loc[pair_df["Scenario"] == s, "Pct_Train"].iloc[0]) for s in sc_c]
    te_c = [float(pair_df.loc[pair_df["Scenario"] == s, "Pct_Test"].iloc[0]) for s in sc_c]
    in_c = [float(pair_df.loc[pair_df["Scenario"] == s, "Pct_Int_Resid"].iloc[0]) for s in sc_c]

    ax3.bar(xc, tr_c, width=0.46, color=BLUE)
    ax3.bar(xc, te_c, width=0.46, bottom=tr_c, color=TEAL)
    ax3.bar(xc, in_c, width=0.46, bottom=[a + b for a, b in zip(tr_c, te_c)], color=ORANGE)
    for idx_i, (a, b, c) in enumerate(zip(tr_c, te_c, in_c)):
        if a >= 5.5:
            ax3.text(idx_i, a / 2, f"{a:.1f}%", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        if b >= 5.5:
            ax3.text(idx_i, a + b / 2, f"{b:.1f}%", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        if c >= 5.5:
            ax3.text(idx_i, a + b + c / 2, f"{c:.1f}%", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["200, no signal gain\nSD = 0.029", "N = 200 added signal\nSD = 0.036", "N = 600 added signal\nSD = 0.019"], fontsize=8.0)
    ax3.set_xlabel("Anchor scenario (500 train × 100 test)")
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Pairwise $\\Delta_{B-A}$ variance share (%)")
    ax3.grid(axis="y", color=GRID_COL, alpha=0.35, lw=0.7)
    panel_header(ax3, "c", "Variance of the paired difference")

    fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.17, wspace=0.27)
    save_all_formats(fig, "Figure_3_BMC_Final")


def build_figure_4() -> None:
    df = pd.read_csv(TAB_DIR / "aggregate_results/Table_S2_NestedC_Learning_Curves.csv")
    df["Endpoint"] = df["Endpoint"].str.strip().str.lower()

    ep_meta = [
        ("ki67",   BLUE,   "o", "Ki-67 ($N_{\\max} = 196$)"),
        ("lauren", AMBER,  "s", "Lauren ($N_{\\max} = 168$)"),
        ("lnm",    TEAL,   "^", "LNM ($N_{\\max} = 194$)"),
        ("lvi",    RED,    "D", "LVI ($N_{\\max} = 191$)"),
        ("pni",    PURPLE, "P", "PNI ($N_{\\max} = 194$)"),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.75))

    for ep, col, mk, lbl in ep_meta:
        sub = df[df["Endpoint"] == ep].sort_values("Sample_Size_n")
        ax1.plot(sub["Sample_Size_n"], sub["Mean_All4_CI95_Width"], color=col, marker=mk, lw=2.0, markersize=5.4, label=lbl)
        ax2.plot(sub["Sample_Size_n"], sub["Top1_Selection_Frequency_Pct"], color=col, marker=mk, lw=2.0, markersize=5.4, label=lbl)
        ax3.plot(sub["Sample_Size_n"], sub["Mean_Pairwise_Kendall_Tau"], color=col, marker=mk, lw=2.0, markersize=5.4, label=lbl)

    ax1.axhline(0.12, color=INK, ls="--", lw=1.1, label="Reference CI width = 0.12")
    ax1.set_xlim(42, 206)
    ax1.set_ylim(0.105, 0.345)
    ax1.set_xlabel("Subsampled cohort size $n$ ($N_{\\max}$: CV split seeds)")
    ax1.set_ylabel("Mean 4-encoder 95% DeLong CI width")
    ax1.legend(fontsize=7.6, loc="upper right")
    ax1.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax1, "a", "Conditional OOF CI width contraction")

    ax2.axhline(80.0, color=INK, ls="--", lw=1.15, label="80% stability reference")
    ax2.set_xlim(42, 206)
    ax2.set_ylim(22, 92)
    ax2.set_xlabel("Cohort size $n$ ($n < N_{\\max}$: subsamples; $N_{\\max}$: CV seeds)")
    ax2.set_ylabel("Top-1 selection frequency (%)")
    ax2.text(
        0.04, 0.94,
        "At fixed $N_{\\max}$ (CV split seed only):\nTop-1 stability = 50.5%–70.5%",
        transform=ax2.transAxes, va="top", ha="left", fontsize=7.8, fontweight="bold",
        color="#9B1C1C",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDF2F2", ec="#FCA5A5", lw=0.9),
    )
    ax2.legend(fontsize=7.6, loc="upper right", bbox_to_anchor=(0.98, 0.85))
    ax2.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax2, "b", "Nested-C Top-1 selection frequency")

    ax3.axhline(0.0, color=INK, ls=":", lw=1.1, label="$\\tau = 0$ (random concordance)")
    ax3.set_xlim(42, 206)
    ax3.set_ylim(-0.06, 0.66)
    ax3.set_xlabel("Cohort size $n$ (200 repeated evaluations/cell)")
    ax3.set_ylabel("Mean pairwise Kendall's $\\tau$")
    ax3.text(
        0.04, 0.94,
        "At fixed $N_{\\max}$ (200 CV split seeds only):\n"
        "• Kendall's $\\tau$ = 0.286–0.556\n"
        "• Top-vs-bottom DeLong $p < 0.05$ = 2.5%–41.5%\n"
        "• Mean $\\Delta\\mathrm{AUROC}$ gap = 0.0030–0.0081",
        transform=ax3.transAxes, va="top", ha="left", fontsize=7.5,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#CBD5E1", lw=0.9),
    )
    ax3.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax3, "c", "Full-rank concordance (Kendall's $\\tau$)")

    handles, labels = ax1.get_legend_handles_labels()
    ep_handles, ep_labels = handles[:5], labels[:5]
    ax1.legend([handles[5]], [labels[5]], fontsize=7.6, loc="upper right")
    ax2_h, ax2_l = ax2.get_legend_handles_labels()
    ax2.legend([ax2_h[5]], [ax2_l[5]], fontsize=7.6, loc="upper right", bbox_to_anchor=(0.98, 0.85))
    ax3_h, ax3_l = ax3.get_legend_handles_labels()
    ax3.legend([ax3_h[5]], [ax3_l[5]], fontsize=7.6, loc="lower right")

    fig.legend(ep_handles, ep_labels, loc="lower center", bbox_to_anchor=(0.52, 0.005),
               ncol=5, fontsize=8.3, columnspacing=1.3, handletextpad=0.5)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.21, wspace=0.26)
    save_all_formats(fig, "Figure_5_BMC_Final")


def build_figure_5() -> None:
    df = pd.read_csv(TAB_DIR / "aggregate_results/Table_S1_Bootstrap_Sensitivity.csv")

    bounds = df["Cov_MC_CI95"].astype(str).str.strip("[]").str.split(",", expand=True).astype(float)
    df["Cov_Lo"] = bounds[0]
    df["Cov_Hi"] = bounds[1]

    scenarios = [
        ("Sym_Null_N100",   "Symmetric null (N = 100)"),
        ("Asym_Null_N200",  "No added signal (N = 200)"),
        ("Asym_Alt06_N200", "Added signal (N = 200)"),
        ("Asym_Alt06_N600", "Added signal (N = 600)"),
    ]
    budgets = [60, 500, 2000]
    bx = np.arange(len(budgets))

    fig, axes = plt.subplots(2, 4, figsize=(14.4, 6.7), sharex=True)

    for col_idx, (sc_key, sc_title) in enumerate(scenarios):
        ax_se = axes[0, col_idx]
        ax_cv = axes[1, col_idx]
        sub_sc = df[df["Scenario"] == sc_key]

        for m_key, col, ls, mk, offset, m_lbl in [
            ("T0E1_Boot_TestOnly", RED, "--", "s", -0.06, "T0E1 (Test-only bootstrap)"),
            ("T1E1_Crossed_TrainBoot_TestBoot", TEAL, "-", "o", +0.06, "T1E1 (Crossed train×test bootstrap)"),
        ]:
            s = sub_sc[sub_sc["Method"] == m_key].set_index("Inner_Boot_B").loc[budgets]

            ax_se.plot(bx + offset, s["Mean_Est_SE"], color=col, ls=ls, marker=mk, lw=1.9, markersize=5.2, label=m_lbl)

            cov = s["Alg_CI95_Coverage"].to_numpy()
            yerr_lo = np.clip(cov - s["Cov_Lo"].to_numpy(), 0.0, None)
            yerr_hi = np.clip(s["Cov_Hi"].to_numpy() - cov, 0.0, None)
            ax_cv.errorbar(
                bx + offset, cov, yerr=[yerr_lo, yerr_hi],
                color=col, ls=ls, marker=mk, lw=1.9, markersize=5.2,
                capsize=3.2, elinewidth=1.1, label=m_lbl,
            )

        ax_se.set_title(sc_title, fontsize=9.4, fontweight="bold", color="#334155", pad=7)
        ax_se.set_ylim(0.0, 0.105)
        ax_se.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)

        ax_cv.axhline(0.95, color=INK, ls="--", lw=1.15, label="Nominal 95% coverage")
        ax_cv.set_ylim(0.76, 1.02)
        ax_cv.set_xticks(bx)
        ax_cv.set_xticklabels(["60", "500", "2,000"])
        ax_cv.set_xlabel("Inner bootstrap budget ($B$)")
        ax_cv.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)

        if col_idx > 0:
            ax_se.tick_params(labelleft=False)
            ax_cv.tick_params(labelleft=False)

    axes[0, 0].set_ylabel("Mean estimated SE")
    axes[1, 0].set_ylabel("Algorithm-level 95% coverage\n(mean & MC 95% CI, $N_{\\mathrm{sim}} = 150$)")

    axes[0, 0].text(-0.26, 1.21, "a", transform=axes[0, 0].transAxes, fontsize=13.5, fontweight="bold", color=INK)
    axes[0, 0].text(-0.17, 1.215, "Estimated standard error stability across $B$", transform=axes[0, 0].transAxes, fontsize=10.3, fontweight="bold", color=INK)
    axes[1, 0].text(-0.26, 1.08, "b", transform=axes[1, 0].transAxes, fontsize=13.5, fontweight="bold", color=INK)
    axes[1, 0].text(-0.17, 1.085, "Algorithm-level 95% CI coverage and Monte Carlo 95% intervals", transform=axes[1, 0].transAxes, fontsize=10.3, fontweight="bold", color=INK)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=3, fontsize=8.3)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.09, hspace=0.28, wspace=0.11)
    save_all_formats(fig, "Figure_4_BMC_Final")


def build_figure_s1() -> None:
    df_sim = pd.read_csv(TAB_DIR / "aggregate_results/Table_S3_RuleD_Decision_Matrix.csv")
    df_sens = pd.read_csv(WP10_DIR / "wp10_cost_penalty_utility_matrix.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.45))

    sub6 = df_sim[df_sim["Rho"] == 0.6]
    ns = [100, 200, 400, 600]
    styles = [
        ("RuleA_SingleSplit",           SLATE, "--", "Rule A: Single draw"),
        ("RuleB_MeanOfFive",           BLUE,  "-.", "Rule B: Five-draw mean"),
        ("RuleC_StrictRevert_m0.01",    RED,   "-",  "Rule C: Strict revert"),
        ("RuleD_Tiered_CandidateAware", TEAL,  "-",  "Rule D: Candidate framework"),
    ]
    for rk, col, ls, lbl in styles:
        s_f = [float(sub6[(sub6["Scenario"].isin(["S1_Null_Equal", "S2_Simple_Better"])) & (sub6["N"] == n) & (sub6["Rule"] == rk)]["False_Superiority_Claim_Pct"].mean()) for n in ns]
        s_t = [float(sub6[(sub6["Scenario"].isin(["S3_Modest_Complex", "S4_Clear_Complex"])) & (sub6["N"] == n) & (sub6["Rule"] == rk)]["Best_Challenger_Carried_Pct"].mean()) for n in ns]
        ax1.plot(ns, s_f, color=col, ls=ls, marker="o", lw=2.0, markersize=5.0, label=lbl)
        ax2.plot(ns, s_t, color=col, ls=ls, marker="o", lw=2.0, markersize=5.0, label=lbl)

    s1_200_d = float(sub6[(sub6["Scenario"] == "S1_Null_Equal") & (sub6["N"] == 200) & (sub6["Rule"] == "RuleD_Tiered_CandidateAware")]["False_Superiority_Claim_Pct"].iloc[0])
    s2_200_d = float(sub6[(sub6["Scenario"] == "S2_Simple_Better") & (sub6["N"] == 200) & (sub6["Rule"] == "RuleD_Tiered_CandidateAware")]["False_Superiority_Claim_Pct"].iloc[0])
    avg_200_d = (s1_200_d + s2_200_d) / 2.0
    ax1.annotate(
        f"Rule D, N = 200 (S1):\n{s1_200_d:.1f}% adopted (S2: {s2_200_d:.2f}%)",
        xy=(200, avg_200_d), xytext=(215, 22),
        arrowprops=dict(arrowstyle="->", color="#006B4E", lw=1.1),
        fontsize=7.6, color="#006B4E",
        bbox=dict(boxstyle="round,pad=0.32", fc="#E6F7F2", ec=TEAL, lw=0.9),
    )
    ax1.set_xlabel("Sample size N (ρ = 0.60)")
    ax1.set_ylabel("False adoption rate (%)")
    ax1.set_ylim(-3, 76)
    ax1.set_xticks(ns)
    ax1.legend(fontsize=7.5, loc="upper right")
    ax1.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax1, "a", "False adoption (S1, S2)")

    ax2.set_xlabel("Sample size N (ρ = 0.60)")
    ax2.set_ylabel("Best challenger adopted or retained (%)")
    ax2.set_ylim(0, 104)
    ax2.set_xticks(ns)
    ax2.legend(fontsize=7.5, loc="lower right")
    ax2.grid(axis="y", color=GRID_COL, alpha=0.45, lw=0.7)
    panel_header(ax2, "b", "Best challenger carried forward (S3, S4)")

    lams = sorted(df_sens["Complexity_Cost_Lambda"].unique())
    fps = sorted(df_sens["False_Claim_Penalty"].unique())
    mat = np.zeros((len(fps), len(lams)))
    for i, fp in enumerate(fps):
        for j, lc in enumerate(lams):
            sc = df_sens[(df_sens["Complexity_Cost_Lambda"] == lc) & (df_sens["False_Claim_Penalty"] == fp)]
            ud = float(sc.loc[sc["Rule"] == "RuleD_Tiered_CandidateAware", "Net_Decision_Utility"].iloc[0])
            ub = float(sc.loc[sc["Rule"] == "RuleB_MeanOfFive", "Net_Decision_Utility"].iloc[0])
            uc = float(sc.loc[sc["Rule"] == "RuleC_StrictRevert_m0.01", "Net_Decision_Utility"].iloc[0])
            margin = ud - max(ub, uc)
            mat[i, j] = margin
            ax3.text(j, i, f"+{margin*100:.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold",
                     color="#ffffff" if margin > 0.0085 else INK)

    im = ax3.imshow(mat * 100.0, cmap="YlGn", aspect="auto", vmin=0.0, vmax=1.3)
    ax3.spines["top"].set_visible(True)
    ax3.spines["right"].set_visible(True)
    ax3.set_xticks(np.arange(len(lams)))
    ax3.set_xticklabels([f"{x:.3f}" for x in lams], fontsize=8.0)
    ax3.set_yticks(np.arange(len(fps)))
    ax3.set_yticklabels([f"{x:.2f}" for x in fps], fontsize=8.0)
    ax3.set_xlabel("Preset complexity cost ($\\lambda_{\\mathrm{comp}}$)")
    ax3.set_ylabel("Preset false-claim penalty")
    cb = fig.colorbar(im, ax=ax3, fraction=0.048, pad=0.04)
    cb.ax.tick_params(labelsize=7.8)
    cb.set_label("Net utility gain ($\\times 10^{-2}$)", fontsize=8.2)
    panel_header(ax3, "c", "Scenario utility gain: Rule D ($\\times 10^{-2}$)")

    fig.subplots_adjust(left=0.055, right=0.97, top=0.88, bottom=0.15, wspace=0.28)
    save_all_formats(fig, "Figure_S1_BMC_Final")


def main() -> None:
    set_bmc_style()
    build_figure_4()
    build_figure_5()
    build_figure_2()
    build_figure_3()
    build_figure_s1()
    print("Figures 2–5 and S1 completed.")


if __name__ == "__main__":
    main()
