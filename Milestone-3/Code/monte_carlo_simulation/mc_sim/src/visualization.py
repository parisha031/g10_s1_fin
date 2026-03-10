"""
visualization.py
================
All plots required by:
  • histogram.cpp  (loss distribution histogram)
  • Research paper Figure 1, 2, 3  (Benhamed & Gassouma 2023)
  • Scribe M1 & M2 descriptions
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── shared style ─────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "font.size"        : 10,
    "axes.titlesize"   : 12,
    "axes.labelsize"   : 10,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "figure.dpi"       : 150,
    "savefig.dpi"      : 150,
    "savefig.bbox"     : "tight",
})

M = 1e6   # CHF millions


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ═══════════════════════════════════════════════════════════════
# 1.  LOSS DISTRIBUTION HISTOGRAM  (exact mirror of histogram.cpp)
#     - 30 bins of width 10 CHFm
#     - Y-axis: Frequency (raw count)
#     - Metrics annotation box (Expected loss, VaR 95/99, ES 95/99)
#     - X-axis labelled "Loss in CHFm"
# ═══════════════════════════════════════════════════════════════
def _find_suitable_max_bound(n: int) -> int:
    """Port of find_suitable_max_bound() in histogram.cpp."""
    scale = [1, 1.5, 2, 2.5, 3, 3.5, 4.5, 5, 6, 8]
    i = 1
    while True:
        for s in scale:
            m = int(s * i * 10)
            if m >= n:
                return m
        i *= 10


def plot_loss_histogram(losses: np.ndarray, metrics: dict,
                        sim_info: str, out_path: str):
    """Direct Python equivalent of create_histogram() in histogram.cpp."""
    BIN_SIZE        = 10_000_000   # 10 CHFm  (histogram.cpp: bin_size)
    NUMBER_OF_BINS  = 30           # histogram.cpp constant

    losses_sorted = np.sort(losses)

    # Build bins exactly as in histogram.cpp
    bins_count = np.zeros(NUMBER_OF_BINS, dtype=int)
    for loss in losses:
        idx = int(loss / BIN_SIZE)
        if 0 <= idx < NUMBER_OF_BINS:
            bins_count[idx] += 1

    max_bin = _find_suitable_max_bound(int(bins_count.max()))

    # ── figure layout ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.patch.set_facecolor("white")

    x_left  = np.arange(NUMBER_OF_BINS) * BIN_SIZE / M
    x_right = x_left + BIN_SIZE / M

    # Blue bars (Gdiplus::Color::Blue in C++)
    ax.bar(x_left, bins_count, width=BIN_SIZE / M,
           align="edge", color="#0000FF", edgecolor="white",
           linewidth=0.3, zorder=2)

    # Y-axis: 11 tick marks (0 … max_bin, step = max_bin/10)
    y_ticks = [max_bin // 10 * k for k in range(11)]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{t:,}" for t in y_ticks], fontsize=8)
    ax.set_ylim(0, max_bin * 1.05)

    # X-axis: every 2nd bin edge labelled  (i*10 CHFm notation from C++)
    x_tick_pos = [i * 2 * BIN_SIZE / M for i in range(NUMBER_OF_BINS // 2 + 1)]
    x_tick_lbl = [str(i * 20) for i in range(NUMBER_OF_BINS // 2 + 1)]
    ax.set_xticks(x_tick_pos)
    ax.set_xticklabels(x_tick_lbl, fontsize=8)
    ax.set_xlim(0, NUMBER_OF_BINS * BIN_SIZE / M)

    ax.set_xlabel("Loss in CHFm", fontsize=9)
    ax.set_ylabel("Frequency", fontsize=9)
    ax.grid(axis="y", alpha=0.25, zorder=0)

    # Title  (matches histogram.cpp title format)
    n = metrics["n_iterations"]
    if n < 10_000:
        n_str = str(n)
    elif n < 1_000_000:
        n_str = f"{n // 1000}k"
    else:
        n_str = f"{n / 1e6:.2f}M"
    ax.set_title(f"Loss distribution ({n_str} iterations)",
                 fontsize=13, fontweight="bold", pad=10)

    # Metrics annotation box (right side, mirrors histogram.cpp desc/vals)
    labels = ["Expected loss", "VaR 95%", "VaR 99%", "ES 95%", "ES 99%"]
    values = [
        metrics["expected_loss"] / M,
        metrics["var95"]          / M,
        metrics["var99"]          / M,
        metrics["es95"]           / M,
        metrics["es99"]           / M,
    ]
    box_lines = "\n".join(f"{l:<15} {v:>8.2f}" for l, v in zip(labels, values))
    ax.text(0.98, 0.97, box_lines,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white",
                      ec="gray", alpha=0.9))

    # Footer  (sim_info  ↔  sub in histogram.cpp)
    fig.text(0.01, -0.02, sim_info, fontsize=7, color="#555555")

    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 2.  LOSS CDF
# ═══════════════════════════════════════════════════════════════
def plot_loss_cdf(losses: np.ndarray, metrics: dict, out_path: str):
    sorted_L = np.sort(losses)
    cdf      = np.arange(1, len(sorted_L) + 1) / len(sorted_L)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(sorted_L / M, cdf, color="#1f77b4", lw=1.5, label="Empirical CDF")

    for val, q, color, ls in [
        (metrics["expected_loss"], None,  "green",   "--"),
        (metrics["var95"],         0.95,  "orange",  "-."),
        (metrics["var99"],         0.99,  "red",     "-."),
        (metrics["var999"],        0.999, "darkred", "-"),
    ]:
        lbl = f"E[L] = {val/M:.2f} CHFm" if q is None else \
              f"VaR {q*100:.1f}% = {val/M:.2f} CHFm"
        ax.axvline(val / M, color=color, linestyle=ls, lw=1.4, label=lbl)
        if q:
            ax.axhline(q, color=color, linestyle=":", lw=0.7, alpha=0.5)

    ax.set_xlabel("Loss in CHFm")
    ax.set_ylabel("Cumulative Probability  P(L ≤ l)")
    ax.set_title("Cumulative Distribution Function of Portfolio Loss\n"
                 r"$VaR_{99.9\%}(L)=\inf\{l : P(L\leq l)\geq 0.999\}$")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 3.  LOSS DENSITY (PDF)
# ═══════════════════════════════════════════════════════════════
def plot_loss_density(losses: np.ndarray, metrics: dict, out_path: str):
    losses_m = losses / M

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(losses_m, bins=60, density=True,
            color="#aec7e8", edgecolor="white", lw=0.3,
            label="Empirical density", zorder=2)

    kde   = stats.gaussian_kde(losses_m)
    xr    = np.linspace(losses_m.min(), losses_m.max(), 600)
    ax.plot(xr, kde(xr), color="#1f77b4", lw=2, label="KDE", zorder=3)

    for val, lbl, color in [
        (metrics["expected_loss"], "E[L]",        "green"),
        (metrics["var99"],         "VaR 99%",      "red"),
        (metrics["var999"],        "VaR 99.9%",    "darkred"),
        (metrics["es99"],          "ES 99%",       "purple"),
    ]:
        ax.axvline(val / M, color=color, linestyle="--", lw=1.5,
                   label=f"{lbl} = {val/M:.2f}")

    # shade tail beyond VaR 99.9%
    tail_x = xr[xr >= metrics["var999"] / M]
    if len(tail_x):
        ax.fill_between(tail_x, kde(tail_x), alpha=0.3,
                        color="darkred", label="Tail (> VaR 99.9%)")

    ax.set_xlabel("Loss in CHFm")
    ax.set_ylabel("Probability Density")
    ax.set_title("Portfolio Loss Probability Density Function\n"
                 "(Monte Carlo Simulation – Gaussian Single-Factor Model)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 4.  DEFAULT PROBABILITY PER BORROWER  (Figure 1 in paper)
# ═══════════════════════════════════════════════════════════════
def plot_default_probability(capital_df: pd.DataFrame, out_path: str):
    pds = capital_df["pd"].values
    x   = np.arange(1, len(pds) + 1)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(x, pds * 100, color="#1f77b4", width=0.8,
           edgecolor="white", lw=0.2, zorder=2)
    ax.axhline(50, color="red", linestyle="--", lw=1.3,
               label="50% threshold")

    below = (pds < 0.5).sum()
    ax.text(0.02, 0.93,
            f"{below/len(pds)*100:.0f}% borrowers have PD < 50%\n"
            f"{(1-below/len(pds))*100:.0f}% borrowers have PD ≥ 50%",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="lightyellow", ec="gray"))

    ax.set_xlabel("Borrower ID")
    ax.set_ylabel("Default Probability (%)")
    ax.set_title("Distribution of Borrowers' Default Probability\n"
                 "(Figure 1 – Benhamed & Gassouma 2023, JRFM 16:241)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 5.  ECONOMIC vs BASEL SYSTEMATIC RISK  (Figure 2 in paper)
# ═══════════════════════════════════════════════════════════════
def plot_systematic_risk(capital_df: pd.DataFrame, out_path: str):
    df = capital_df.sort_values("pd").reset_index(drop=True)
    x  = np.arange(1, len(df) + 1)

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(x, df["regulatory_sensitivity"], "o-",
            color="#d62728", ms=3, lw=1.5,
            label="Basel Systematic Risk (Regulatory w)")
    ax.plot(x, df["economic_sensitivity"], "o-",
            color="#1f77b4", ms=3, lw=1.5,
            label="Economic Systematic Risk (Simulated w = alpha)")
    ax.fill_between(x, df["economic_sensitivity"],
                    df["regulatory_sensitivity"],
                    alpha=0.12, color="gray",
                    label="Over-estimation gap")

    ax.set_xlabel("Borrowers (sorted by PD ascending)")
    ax.set_ylabel("Systematic Risk Sensitivity  w")
    ax.set_title("Economic vs Basel Systematic Risk Sensitivity\n"
                 "(Figure 2 – Benhamed & Gassouma 2023)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 6.  ECONOMIC vs REGULATORY CAPITAL REQUIREMENT  (Figure 3)
# ═══════════════════════════════════════════════════════════════
def plot_capital_requirement(capital_df: pd.DataFrame, out_path: str):
    df = capital_df.sort_values("pd").reset_index(drop=True)
    x  = np.arange(1, len(df) + 1)

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(x - 0.22, df["regulatory_capital"] * 100,
           width=0.44, color="#d62728", alpha=0.85,
           label="Regulatory Capital (Basel III)", zorder=3)
    ax.bar(x + 0.22, df["economic_capital"] * 100,
           width=0.44, color="#1f77b4", alpha=0.85,
           label="Economic Capital (Analytical)", zorder=3)

    avg_r = df["regulatory_capital"].mean() * 100
    avg_e = df["economic_capital"].mean() * 100
    ax.axhline(avg_r, color="#d62728", linestyle="--", lw=1,
               label=f"Avg Regulatory: {avg_r:.2f}%")
    ax.axhline(avg_e, color="#1f77b4", linestyle="--", lw=1,
               label=f"Avg Economic: {avg_e:.2f}%")

    ax.set_xlabel("Borrowers (sorted by PD ascending)")
    ax.set_ylabel("Capital Requirement  (% of EAD)")
    ax.set_title("Economic vs Regulatory Capital Requirement per Borrower\n"
                 "(Figure 3 – Benhamed & Gassouma 2023)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 7.  CAPITAL COMPARISON SUMMARY  (bar chart + stats table)
# ═══════════════════════════════════════════════════════════════
def plot_capital_summary(capital_df: pd.DataFrame,
                         mc_metrics: dict, out_path: str):
    avg_reg  = capital_df["regulatory_capital"].mean() * 100
    avg_econ = capital_df["economic_capital"].mean()   * 100
    total_ead = capital_df["ead"].sum()
    mc_pct   = mc_metrics["economic_capital"] / total_ead * 100

    fig = plt.figure(figsize=(14, 5.5))
    gs  = gridspec.GridSpec(1, 2, width_ratios=[1, 1.4], wspace=0.35)

    # ── bar chart ───────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    labels  = ["Regulatory\n(Basel III)", "Economic\n(Analytical)",
               "Economic\n(Monte Carlo)"]
    heights = [avg_reg, avg_econ, mc_pct]
    colors  = ["#d62728", "#1f77b4", "#2ca02c"]

    bars = ax1.bar(labels, heights, color=colors, width=0.5,
                   edgecolor="white", lw=1.5)
    for bar, h in zip(bars, heights):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 h + max(heights) * 0.02,
                 f"{h:.2f}%", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")

    ax1.set_ylabel("Capital Requirement (% of EAD)")
    ax1.set_title("Capital Comparison\n(Portfolio Average)")
    ax1.set_ylim(0, max(heights) * 1.30)
    ax1.grid(axis="y", alpha=0.25)

    # ── descriptive stats table ──────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")

    avg_w_reg  = capital_df["regulatory_sensitivity"].mean()
    avg_w_econ = capital_df["economic_sensitivity"].mean()
    avg_cp_reg = capital_df["regulatory_cond_prob"].mean()
    avg_cp_ec  = capital_df["economic_cond_prob"].mean()
    avg_ml_reg = capital_df["regulatory_max_loss"].mean() * 100
    avg_ml_ec  = capital_df["economic_max_loss"].mean()   * 100
    avg_el     = capital_df["expected_loss"].mean()        * 100

    rows = [
        ["Metric",                     "Regulatory",        "Economic"],
        ["Mean Sensitivity (w)",        f"{avg_w_reg:.4f}",  f"{avg_w_econ:.4f}"],
        ["Mean Cond. Probability",      f"{avg_cp_reg:.4f}", f"{avg_cp_ec:.4f}"],
        ["Mean Maximum Loss (%EAD)",    f"{avg_ml_reg:.2f}%",f"{avg_ml_ec:.2f}%"],
        ["Mean Expected Loss (%EAD)",   f"{avg_el:.2f}%",    f"{avg_el:.2f}%"],
        ["Mean Capital Req. (%EAD)",    f"{avg_reg:.2f}%",   f"{avg_econ:.2f}%"],
        ["Monte Carlo Economic Cap.",   "—",                 f"{mc_pct:.2f}%"],
        ["Overestimation (Reg−Econ)",   f"{avg_reg-avg_econ:+.2f}pp", ""],
    ]

    tbl = ax2.table(cellText=rows[1:], colLabels=rows[0],
                    cellLoc="center", loc="center",
                    colWidths=[0.48, 0.26, 0.26])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.9)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eaf0fb")
    ax2.set_title("Descriptive Statistics Summary\n"
                  "(Tables 3 & 4 – Benhamed & Gassouma 2023)",
                  pad=14, fontsize=10)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 8.  CORRELATION HEATMAP  (Cholesky input)
# ═══════════════════════════════════════════════════════════════
def plot_correlation_heatmap(corr: np.ndarray, out_path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Correlation")

    labels = ["CH (Switzerland)", "EU (Europe)", "REST (Other)"]
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=8)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=12, color="black")

    ax.set_title("Inter-Region Correlation Matrix\n"
                 "(Cholesky decomposition input – main.cpp)")
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 9.  MONTE CARLO CONVERGENCE  (E[L], VaR 99%, VaR 99.9%)
# ═══════════════════════════════════════════════════════════════
def plot_convergence(losses: np.ndarray, out_path: str):
    n = len(losses)
    checkpoints = np.unique(
        np.logspace(2, np.log10(n), 60).astype(int)
    )

    el_v, v99_v, v999_v = [], [], []
    for k in checkpoints:
        sub = losses[:k]
        el_v.append(sub.mean() / M)
        v99_v.append(np.percentile(sub, 99)   / M)
        v999_v.append(np.percentile(sub, 99.9) / M)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, vals, lbl, color in zip(
        axes,
        [el_v, v99_v, v999_v],
        ["Expected Loss  E[L]", "VaR 99%", "VaR 99.9%"],
        ["green", "red", "darkred"],
    ):
        ax.plot(checkpoints, vals, color=color, lw=1.5)
        ax.axhline(vals[-1], color=color, linestyle="--", lw=0.9, alpha=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("Number of Iterations")
        ax.set_ylabel("CHFm")
        ax.set_title(f"Convergence: {lbl}")
        ax.grid(alpha=0.25)

    fig.suptitle("Monte Carlo Convergence Analysis  –  CSE 400 Project",
                 fontsize=13, y=1.03)
    plt.tight_layout()
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# 10.  CONDITIONAL DEFAULT PROBABILITY  (systematic risk effect)
# ═══════════════════════════════════════════════════════════════
def plot_conditional_default_prob(capital_df: pd.DataFrame, out_path: str):
    df = capital_df.sort_values("pd").reset_index(drop=True)
    x  = np.arange(1, len(df) + 1)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, df["regulatory_cond_prob"] * 100, "o-",
            color="#d62728", ms=3, lw=1.5,
            label="Regulatory Conditional Probability  Pr_reg(x)")
    ax.plot(x, df["economic_cond_prob"] * 100, "o-",
            color="#1f77b4", ms=3, lw=1.5,
            label="Economic Conditional Probability  Pr_econ(x)")
    ax.plot(x, df["pd"] * 100, "k--", lw=1, ms=2,
            label="Unconditional PD")

    ax.set_xlabel("Borrowers (sorted by PD)")
    ax.set_ylabel("Probability (%)")
    ax.set_title(r"Conditional vs Unconditional Default Probability"
                 "\n"
                 r"$Pr(x)=\Phi\!\left(\frac{\Phi^{-1}(PD)-w\cdot\Phi^{-1}(99.9\%)}{\sqrt{1-w^2}}\right)$")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, out_path)


# ═══════════════════════════════════════════════════════════════
# MASTER CALL
# ═══════════════════════════════════════════════════════════════
def generate_all_plots(losses, metrics, capital_df, corr_matrix,
                       sim_info, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    print("\n── Generating plots ──────────────────────────────────")

    plot_loss_histogram(losses, metrics, sim_info,
                        f"{out_dir}/01_histogram.png")
    plot_loss_cdf(losses, metrics,
                  f"{out_dir}/02_loss_cdf.png")
    plot_loss_density(losses, metrics,
                      f"{out_dir}/03_loss_density.png")
    plot_default_probability(capital_df,
                             f"{out_dir}/04_default_probability.png")
    plot_systematic_risk(capital_df,
                         f"{out_dir}/05_systematic_risk.png")
    plot_capital_requirement(capital_df,
                             f"{out_dir}/06_capital_requirement.png")
    plot_capital_summary(capital_df, metrics,
                         f"{out_dir}/07_capital_summary.png")
    plot_correlation_heatmap(corr_matrix,
                             f"{out_dir}/08_correlation_heatmap.png")
    plot_convergence(losses,
                     f"{out_dir}/09_convergence.png")
    plot_conditional_default_prob(capital_df,
                                  f"{out_dir}/10_conditional_default_prob.png")

    print(f"\n  ✓  10 plots saved to  {out_dir}/")
