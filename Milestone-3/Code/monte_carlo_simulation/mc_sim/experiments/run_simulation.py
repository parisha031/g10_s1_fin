"""
experiments/run_simulation.py
==============================
Batch experiment runner  –  compares results across different
portfolio sizes and iteration counts.

Run from the project root:
    python experiments/run_simulation.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

from simulation    import LoanPortfolio, MonteCarloSimulator, BaselCapital
from visualization import generate_all_plots

RESULTS = Path(__file__).parent / "results"
CHF_M   = 1e6


def run_one(name, n_loans, n_iter, seed=42):
    print(f"\n{'─'*56}")
    print(f"  Experiment: {name}  |  loans={n_loans:,}  iter={n_iter:,}")
    print(f"{'─'*56}")

    portfolio = LoanPortfolio()
    portfolio.generate_synthetic(n_loans, seed)

    sim    = MonteCarloSimulator(portfolio, seed=seed)
    losses = sim.run(n_iter=n_iter)
    metrics= sim.compute_metrics()
    cap_df = BaselCapital.compute_portfolio(portfolio.loans)

    exp_dir = RESULTS / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    sim_info = (f"Experiment: {name}  |  loans={n_loans:,}  "
                f"iter={n_iter:,}  time={metrics['sim_time_ms']:.0f}ms")

    generate_all_plots(losses, metrics, cap_df,
                       portfolio.corr_matrix, sim_info, str(exp_dir))

    result = dict(
        name            = name,
        n_loans         = n_loans,
        n_iter          = n_iter,
        expected_loss_m = metrics["expected_loss"] / CHF_M,
        var95_m         = metrics["var95"]          / CHF_M,
        var99_m         = metrics["var99"]          / CHF_M,
        var999_m        = metrics["var999"]         / CHF_M,
        es99_m          = metrics["es99"]           / CHF_M,
        econ_cap_m      = metrics["economic_capital"] / CHF_M,
        reg_cap_pct     = cap_df["regulatory_capital"].mean() * 100,
        econ_cap_pct    = cap_df["economic_capital"].mean()   * 100,
        sim_ms          = metrics["sim_time_ms"],
    )
    (exp_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def comparison_plot(results, out_path):
    df  = pd.DataFrame(results)
    cols= ["expected_loss_m", "var999_m", "econ_cap_m",
           "reg_cap_pct", "econ_cap_pct", "sim_ms"]
    lbls= ["Expected Loss (CHFm)", "VaR 99.9% (CHFm)",
           "Economic Capital MC (CHFm)", "Regulatory Cap (%EAD)",
           "Economic Cap Analytical (%EAD)", "Sim Time (ms)"]
    colors = ["green", "darkred", "blue", "orange", "steelblue", "gray"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for ax, col, lbl, color in zip(axes, cols, lbls, colors):
        ax.bar(df["name"], df[col], color=color, alpha=0.82,
               edgecolor="white")
        ax.set_title(lbl, fontsize=10)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
        for i, v in enumerate(df[col]):
            ax.text(i, v * 1.02, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=8)

    fig.suptitle("Experiment Comparison  –  Monte Carlo Credit Risk  (CSE 400)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  Comparison plot → {out_path}")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("=" * 56)
    print("  BATCH EXPERIMENTS  –  CSE 400")
    print("=" * 56)

    experiments = [
        ("small_100loans_10k",   100,  10_000,  42),
        ("medium_500loans_50k",  500,  50_000,  42),
        ("large_1k_loans_100k", 1000, 100_000,  42),
        ("large_1k_loans_200k", 1000, 200_000,  99),
    ]

    all_results = []
    for name, nl, ni, seed in experiments:
        all_results.append(run_one(name, nl, ni, seed))

    # Summary table
    summary = pd.DataFrame(all_results)
    print("\n" + "=" * 56)
    print("RESULTS SUMMARY")
    print("=" * 56)
    print(summary[["name", "n_loans", "n_iter", "expected_loss_m",
                    "var999_m", "reg_cap_pct", "econ_cap_pct",
                    "sim_ms"]].to_string(index=False))

    csv_path = RESULTS / "experiment_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"\n  Summary CSV → {csv_path}")

    comparison_plot(all_results, RESULTS / "comparison.png")
    print("\n  ✓  All experiments done!\n")


if __name__ == "__main__":
    main()
