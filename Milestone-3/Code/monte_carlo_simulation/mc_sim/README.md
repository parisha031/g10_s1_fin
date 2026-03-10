# Monte Carlo Credit Risk Simulation
### CSE 400 – Fundamentals of Probability in Computing

**Paper:** Benhamed & Gassouma (2023) – *Investigation and Modelling of Economic Systematic Risk and Capital Requirement: A Monte Carlo Simulation*, JRFM 16(4):241  
**C++ source:** `main.cpp` + `histogram.cpp` (OpenCL) → converted to Python/NumPy

---

## Quick Start

```bash
# 1. Install dependencies (one time)
pip install -r requirements.txt

# 2. Run with synthetic portfolio  (no data files needed)
python run_simulation.py

# 3. Run with your own CSV files in data/in/
python run_simulation.py --real-data

# 4. Custom options
python run_simulation.py --iterations 200000 --loans 2000 --seed 99

# 5. Batch experiments (multiple configs compared)
python experiments/run_simulation.py
```

---

## Folder Structure

```
monte_carlo_simulation/
│
├── run_simulation.py          ← Main entry point (replaces main.cpp)
├── requirements.txt
├── README.md
│
├── src/
│   ├── simulation.py          ← Core engine (main.cpp + simulation.cl)
│   └── visualization.py       ← All 10 plots (histogram.cpp + paper figures)
│
├── data/
│   ├── in/                    ← Input CSVs
│   │   ├── Correlation.csv    ← 3×3 region correlation matrix
│   │   ├── PD_Table.csv       ← Rating → PD mapping
│   │   ├── Portfolio.csv      ← Loan data (ID, Region, Rating, EAD, LGD)
│   │   └── Factor_Loadings.csv← Factor loading per loan per region
│   └── out/                   ← Generated plots & results (auto-created)
│
└── experiments/
    ├── run_simulation.py      ← Batch experiment runner
    └── results/               ← Per-experiment results
```

---

## Generated Output Files  (`data/out/`)

| File | Description |
|------|-------------|
| `01_histogram.png` | **Loss Distribution Histogram** – exact Python port of `histogram.cpp` (30 bins × 10 CHFm, frequency, metrics box) |
| `02_loss_cdf.png` | Cumulative Distribution Function with VaR lines |
| `03_loss_density.png` | PDF with KDE overlay + tail shading beyond VaR 99.9% |
| `04_default_probability.png` | **Figure 1** from paper – borrower PD distribution |
| `05_systematic_risk.png` | **Figure 2** from paper – Economic vs Basel systematic risk sensitivity |
| `06_capital_requirement.png` | **Figure 3** from paper – Economic vs Regulatory capital per borrower |
| `07_capital_summary.png` | Capital comparison bar chart + descriptive statistics table (Tables 3 & 4) |
| `08_correlation_heatmap.png` | Inter-region correlation matrix (Cholesky input) |
| `09_convergence.png` | Monte Carlo convergence of E[L], VaR 99%, VaR 99.9% |
| `10_conditional_default_prob.png` | Conditional vs unconditional default probability |
| `results_raw.csv` | Raw loss per iteration |
| `capital_comparison.csv` | Per-loan capital breakdown |
| `summary.json` | All metrics as JSON |

---

## Model Description

### Single-Factor Gaussian Model (Basel II/III foundation)

Each borrower has a latent variable:
```
Ui = alpha_i * Y_region  +  gamma_i * epsilon_i
gamma_i = sqrt(1 - alpha_i^2)
```
- `Y_region` = systematic economic factor (shared per region, correlated via Cholesky)
- `epsilon_i` = idiosyncratic shock (borrower-specific, i.i.d. N(0,1))
- Default occurs when `Ui < Phi^{-1}(PD_i)`
- Loss = EAD_i × LGD_i × Default_i
- Portfolio loss `L = sum_i Loss_i`

### Capital Definitions
| Metric | Formula |
|--------|---------|
| Expected Loss | E[L] = mean of simulated losses |
| VaR 99.9% | 99.9th percentile of loss distribution |
| Economic Capital (MC) | VaR 99.9% − E[L] |
| Regulatory Capital (Basel) | Uses IRB formula with regulatory correlation w |

### Basel Regulatory Sensitivity (retail IRB)
```
w_reg = 0.03 × (1 − e^{35×PD}) / (1 − e^{−35})
      + 0.16 × (1 − e^{−35×PD}) / (1 − e^{−35})
```

### Conditional Default Probability
```
Pr(x) = Phi( (Phi^{-1}(PD) − w × Phi^{-1}(99.9%)) / sqrt(1 − w^2) )
```

### Capital Requirement (% of EAD)
```
Capital% = (Pr(x) − PD) × LGD
```

---

## C++ → Python Translation

| C++ component | Python equivalent |
|---|---|
| `main.cpp` `init_cl()` / OpenCL setup | NumPy random engine |
| `main.cpp` `cholesky_lower()` | `src/simulation.py` `cholesky_lower()` (exact port) |
| `main.cpp` `load_data()` | `LoanPortfolio.load_from_files()` |
| `simulation.cl` kernel loop | `MonteCarloSimulator.run()` (batched NumPy) |
| `histogram.cpp` `create_histogram()` | `visualization.py` `plot_loss_histogram()` |
| `histogram.cpp` stable_mean / VaR | `MonteCarloSimulator.compute_metrics()` |
| `histogram.cpp` `find_suitable_max_bound()` | `visualization.py` `_find_suitable_max_bound()` |

---

## Key Finding (replicates Benhamed & Gassouma 2023)

> Regulatory capital **overestimates** economic capital because the Basel Committee's
> regulatory sensitivity (w ≈ 0.23) is far higher than the simulated economic sensitivity
> (w ≈ 0.008), leading banks to hold more capital than necessary and creating an
> arbitrage opportunity.
