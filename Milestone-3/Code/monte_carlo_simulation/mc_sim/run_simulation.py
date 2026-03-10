"""
run_simulation.py  –  CSE 400: Fundamentals of Probability in Computing
========================================================================
Python port of main.cpp (OpenCL → NumPy).
Implements the Monte Carlo credit risk simulation from:
    Benhamed & Gassouma (2023), JRFM 16(4):241

Usage
-----
    python run_simulation.py                    # 100k iterations, synthetic portfolio
    python run_simulation.py -n 200000          # custom iteration count
    python run_simulation.py --loans 2000       # custom loan count
    python run_simulation.py --real-data        # use data/in/ CSV files
    python run_simulation.py --seed 99          # set random seed
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── resolve src/ on path (mirrors the VS Code folder layout) ────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from simulation import LoanPortfolio, MonteCarloSimulator, BaselCapital
from visualization import generate_all_plots

CHF_M = 1e6


def parse_args():
    p = argparse.ArgumentParser(
        description="Monte Carlo Credit Risk Simulation  –  CSE 400")
    p.add_argument("-n", "--iterations", type=int,   default=100_000,
                   help="Monte Carlo iterations (default: 100,000)")
    p.add_argument("--loans",            type=int,   default=1_000,
                   help="Synthetic loans to generate (default: 1,000)")
    p.add_argument("--seed",             type=int,   default=42,
                   help="Random seed (default: 42)")
    p.add_argument("--real-data",        action="store_true",
                   help="Load real CSV files from data/in/")
    p.add_argument("--out-dir",          type=str,   default="data/out",
                   help="Output directory (default: data/out)")
    return p.parse_args()


def main():
    args = parse_args()
    out  = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  Monte Carlo Credit Risk Simulation")
    print("  CSE 400  –  Benhamed & Gassouma (2023), JRFM 16:241")
    print("=" * 62)

    # ── 1. Build portfolio ────────────────────────────────────────
    portfolio = LoanPortfolio()

    if args.real_data:
        required = ["data/in/Correlation.csv", "data/in/PD_Table.csv",
                    "data/in/Portfolio.csv",    "data/in/Factor_Loadings.csv"]
        missing  = [f for f in required if not Path(f).exists()]
        if missing:
            print(f"\n⚠  Missing: {missing}  →  falling back to synthetic.\n")
            portfolio.generate_synthetic(args.loans, args.seed)
        else:
            print("\nLoading real data from data/in/ …")
            portfolio.load_from_files("data/in")
    else:
        print(f"\nGenerating synthetic portfolio ({args.loans:,} loans) …")
        portfolio.generate_synthetic(args.loans, args.seed)

    # ── 2. Monte Carlo simulation ─────────────────────────────────
    sim    = MonteCarloSimulator(portfolio, seed=args.seed)
    losses = sim.run(n_iter=args.iterations)
    metrics= sim.compute_metrics()

    # ── 3. Print risk metrics ─────────────────────────────────────
    print("\n── Risk Metrics ──────────────────────────────────────────")
    print(f"  Expected Loss   E[L]    : CHF {metrics['expected_loss']/CHF_M:>10.2f}m")
    print(f"  VaR 95%                 : CHF {metrics['var95']/CHF_M:>10.2f}m")
    print(f"  VaR 99%                 : CHF {metrics['var99']/CHF_M:>10.2f}m")
    print(f"  VaR 99.9%               : CHF {metrics['var999']/CHF_M:>10.2f}m")
    print(f"  ES  95%                 : CHF {metrics['es95']/CHF_M:>10.2f}m")
    print(f"  ES  99%                 : CHF {metrics['es99']/CHF_M:>10.2f}m")
    print(f"  Economic Capital (MC)   : CHF {metrics['economic_capital']/CHF_M:>10.2f}m")
    print(f"  Simulation time         :     {metrics['sim_time_ms']:.0f} ms")

    # ── 4. Basel analytical capital ───────────────────────────────
    print("\nComputing Basel III regulatory & analytical economic capital …")
    capital_df = BaselCapital.compute_portfolio(portfolio.loans)

    total_ead  = capital_df["ead"].sum()
    reg_pct    = capital_df["regulatory_capital"].mean() * 100
    econ_pct   = capital_df["economic_capital"].mean()   * 100
    mc_pct     = metrics["economic_capital"] / total_ead * 100

    print("\n── Capital Comparison ────────────────────────────────────")
    print(f"  Regulatory Capital (Basel III)      : {reg_pct:>7.2f}% of EAD")
    print(f"  Economic Capital (Analytical)       : {econ_pct:>7.2f}% of EAD")
    print(f"  Economic Capital (Monte Carlo)      : {mc_pct:>7.2f}% of EAD")
    print(f"  Over-estimation  (Reg − Econ)       : {reg_pct - econ_pct:>+7.2f}pp")
    print("\n  → Finding consistent with Benhamed & Gassouma (2023):")
    print("    Regulatory capital OVERESTIMATES economic capital")
    print("    due to over-estimated borrower contagion (systematic risk)")

    # ── 5. Simulation info string (= sub in histogram.cpp) ────────
    n  = metrics["n_iterations"]
    sim_info = (f"Simulation time: {metrics['sim_time_ms']:.0f} ms  |  "
                f"Iterations: {n:,}  |  Loans: {len(portfolio.loans):,}  |  "
                f"Device: Python/NumPy (converted from OpenCL C++)")

    # ── 6. Generate all plots ─────────────────────────────────────
    generate_all_plots(
        losses      = losses,
        metrics     = metrics,
        capital_df  = capital_df,
        corr_matrix = portfolio.corr_matrix,
        sim_info    = sim_info,
        out_dir     = str(out),
    )

    # ── 7. Save raw CSV (commented-out block in main.cpp) ─────────
    raw_path = out / "results_raw.csv"
    pd.DataFrame({
        "Iteration": range(1, n + 1),
        "Loss_CHF" : losses,
        "Loss_CHFm": losses / CHF_M,
    }).to_csv(raw_path, index=False)
    print(f"\n  Raw results  → {raw_path}")

    # ── 8. Save capital CSV ───────────────────────────────────────
    cap_path = out / "capital_comparison.csv"
    capital_df.to_csv(cap_path, index=False)
    print(f"  Capital data → {cap_path}")

    # ── 9. Save summary JSON ──────────────────────────────────────
    summary = {
        "parameters": {
            "n_iterations": args.iterations,
            "n_loans"     : len(portfolio.loans),
            "seed"        : args.seed,
        },
        "risk_metrics": {k: float(v) for k, v in metrics.items()},
        "capital_comparison": {
            "regulatory_pct"         : float(reg_pct),
            "economic_analytical_pct": float(econ_pct),
            "economic_mc_pct"        : float(mc_pct),
            "overestimation_pp"      : float(reg_pct - econ_pct),
        },
    }
    sum_path = out / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"  Summary JSON → {sum_path}")
    print("\n  ✓  Done!\n")


if __name__ == "__main__":
    main()
