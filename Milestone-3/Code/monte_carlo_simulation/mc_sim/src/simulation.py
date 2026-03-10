"""
simulation.py
=============
Python port of main.cpp + simulation.cl (OpenCL kernel replaced by NumPy).

Model (Basel single-factor / Vasicek):
    Ui = alpha_i * Y_region  +  gamma_i * eps_i
    gamma_i = sqrt(1 - alpha_i^2)
    Default_i = 1  iff  Ui < threshold_i = Phi^{-1}(PD_i)
    Li = EAD_i * LGD_i * Default_i
    L  = sum_i Li
"""

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import time

def cholesky_lower(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    L = np.zeros_like(matrix, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            s = float(matrix[i, j])
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                q = np.sqrt(s)
                if abs(q) < np.finfo(float).eps:
                    raise ValueError("Correlation matrix is too singular")
                L[i, i] = q
            elif i > j:
                L[i, j] = s / L[j, j]
            # else: stays 0
    return L


# ─────────────────────────────────────────────────────────────────
# Loan portfolio
# ─────────────────────────────────────────────────────────────────
class LoanPortfolio:
    """Holds all loan data exactly as loan_t structs in main.cpp."""

    REGION_MAP = {"CH": 0, "EU": 1}   # anything else → 2

    def __init__(self):
        self.loans        = []   # list of dicts  (mirrors loan_t)
        self.ch_lower     = None # 3x3 Cholesky lower
        self.corr_matrix  = None

    # ── load from real CSVs (same filenames as in main.cpp) ──────
    def load_from_files(self, data_dir: str = "data/in"):
        d = Path(data_dir)

        # Correlation
        corr_df = pd.read_csv(d / "Correlation.csv", index_col=0)
        corr    = corr_df.values.astype(np.float64)
        self.corr_matrix = corr
        self.ch_lower    = cholesky_lower(corr)

        # PD table
        pd_df  = pd.read_csv(d / "PD_Table.csv")
        pd_map = dict(zip(pd_df.iloc[:, 0].astype(str).str.strip(),
                          pd_df.iloc[:, 1].astype(float)))

        # Portfolio + Factor_Loadings (iterated together like in main.cpp)
        pf = pd.read_csv(d / "Portfolio.csv")
        fl = pd.read_csv(d / "Factor_Loadings.csv")

        norm = stats.norm()
        self.loans = []

        for i in range(len(pf)):
            pf_row = pf.iloc[i]
            fl_row = fl.iloc[i]

            region_str = str(pf_row.get("Region", "OTHER")).strip().upper()
            region_idx = self.REGION_MAP.get(region_str, 2)

            rating = str(pf_row.get("Rating", "BB")).strip()
            ead    = float(pf_row.get("EAD",  500_000))
            lgd    = float(pf_row.get("LGD",  0.45))

            # alpha columns: CH(idx=1), EU(idx=2), REST(idx=3) in Factor_Loadings
            alpha_vals = [float(fl_row.iloc[c]) for c in range(1, min(4, len(fl_row)))]
            while len(alpha_vals) < 3:
                alpha_vals.append(0.2)

            alpha     = alpha_vals[region_idx]
            pd_val    = pd_map.get(rating, 0.02)
            gamma     = np.sqrt(max(0.0, 1.0 - alpha * alpha))
            threshold = norm.ppf(max(1e-9, min(1 - 1e-9, pd_val)))

            self.loans.append(dict(region=region_idx, ead=ead, lgd=lgd,
                                   pd=pd_val, alpha=alpha,
                                   threshold=threshold, gamma=gamma))
        print(f"  Loaded {len(self.loans):,} loans from {data_dir}")
        return self

    # ── synthetic portfolio (used when real CSVs are absent) ─────
    def generate_synthetic(self, n_loans: int = 1000, seed: int = 42):
        rng = np.random.default_rng(seed)

        # 3-region correlation matrix
        corr = np.array([[1.0, 0.6, 0.4],
                         [0.6, 1.0, 0.5],
                         [0.4, 0.5, 1.0]], dtype=np.float64)
        self.corr_matrix = corr
        self.ch_lower    = cholesky_lower(corr)

        PD_MAP = {"AAA": 0.0001, "AA": 0.0005, "A": 0.001,
                  "BBB": 0.005,  "BB": 0.02,   "B": 0.05, "CCC": 0.15}
        ratings  = list(PD_MAP.keys())
        weights  = [0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05]
        regions  = ["CH", "EU", "OTHER"]
        reg_prob = [0.40, 0.40, 0.20]

        norm = stats.norm()
        self.loans = []

        for _ in range(n_loans):
            region_str = rng.choice(regions, p=reg_prob)
            region_idx = self.REGION_MAP.get(region_str, 2)
            rating     = rng.choice(ratings, p=weights)
            ead        = float(rng.uniform(100_000, 5_000_000))
            lgd        = float(rng.uniform(0.30, 0.60))
            alpha      = float(rng.uniform(0.10, 0.40))
            pd_val     = PD_MAP[rating] * float(rng.uniform(0.8, 1.2))
            gamma      = np.sqrt(max(0.0, 1.0 - alpha * alpha))
            threshold  = norm.ppf(max(1e-9, min(1 - 1e-9, pd_val)))

            self.loans.append(dict(region=region_idx, ead=ead, lgd=lgd,
                                   pd=pd_val, alpha=alpha,
                                   threshold=threshold, gamma=gamma))

        print(f"  Generated {len(self.loans):,} synthetic loans")
        return self


# ─────────────────────────────────────────────────────────────────
# Monte Carlo engine  (replaces simulation.cl OpenCL kernel)
# ─────────────────────────────────────────────────────────────────
class MonteCarloSimulator:
    """
    Each iteration:
        1. Draw 3 correlated systematic factors  Y ~ N(0, Sigma)  via Cholesky.
        2. For each loan:  Ui = alpha * Y[region] + gamma * eps_i
        3. Default if Ui < threshold_i
        4. Loss  = sum( EAD_i * LGD_i * default_i )
    """

    def __init__(self, portfolio: LoanPortfolio, seed: int | None = None):
        self.portfolio = portfolio
        self.rng       = np.random.default_rng(seed)
        self.losses    : np.ndarray | None = None
        self.elapsed_ms: float = 0.0

    def run(self, n_iter: int = 100_000, batch: int = 10_000) -> np.ndarray:
        loans   = self.portfolio.loans
        n_loans = len(loans)
        L_lower = self.portfolio.ch_lower          # 3×3

        # Pre-extract arrays for vectorised maths
        regions    = np.array([l["region"]    for l in loans], dtype=np.int32)
        eads       = np.array([l["ead"]       for l in loans], dtype=np.float64)
        lgds       = np.array([l["lgd"]       for l in loans], dtype=np.float64)
        alphas     = np.array([l["alpha"]     for l in loans], dtype=np.float64)
        thresholds = np.array([l["threshold"] for l in loans], dtype=np.float64)
        gammas     = np.array([l["gamma"]     for l in loans], dtype=np.float64)
        loss_given = eads * lgds                   # constant per loan

        print(f"\n  Starting simulation  –  {n_iter:,} iterations | {n_loans:,} loans")
        t0 = time.perf_counter()

        all_losses = np.empty(n_iter, dtype=np.float64)

        for start in range(0, n_iter, batch):
            end    = min(start + batch, n_iter)
            nb     = end - start

            # Correlated systematic factors  (nb × 3)
            z_raw  = self.rng.standard_normal((nb, 3))
            Y      = z_raw @ L_lower.T             # (nb, 3)

            # Systematic component per loan  (nb × n_loans)
            Y_loan = Y[:, regions]                 # broadcast region index

            # Idiosyncratic shocks
            eps    = self.rng.standard_normal((nb, n_loans))

            # Latent variable
            U      = alphas * Y_loan + gammas * eps

            # Default indicator
            def_indicator = (U < thresholds).astype(np.float64)

            # Portfolio loss per iteration
            all_losses[start:end] = (def_indicator * loss_given).sum(axis=1)

        self.elapsed_ms = (time.perf_counter() - t0) * 1000
        self.losses     = all_losses
        print(f"  Done in {self.elapsed_ms:.0f} ms")
        return all_losses

    # ── risk metrics (mirrors the stable_mean / quantile logic in histogram.cpp) ──
    def compute_metrics(self) -> dict:
        if self.losses is None:
            raise RuntimeError("Call run() first")

        L  = np.sort(self.losses)
        n  = len(L)

        def tail_mean(q):
            idx = int(n * q)
            return float(L[idx:].mean())

        el    = float(L.mean())
        var95 = float(L[int(n * 0.95)])
        var99 = float(L[int(n * 0.99)])
        var999= float(L[int(n * 0.999)])
        es95  = tail_mean(0.95)
        es99  = tail_mean(0.99)

        return dict(
            expected_loss   = el,
            var95           = var95,
            var99           = var99,
            var999          = var999,
            es95            = es95,
            es99            = es99,
            economic_capital= var999 - el,
            n_iterations    = n,
            sim_time_ms     = self.elapsed_ms,
        )


# ─────────────────────────────────────────────────────────────────
# Basel III analytical capital (from the paper, Section 2.2–2.3)
# ─────────────────────────────────────────────────────────────────
class BaselCapital:
    """
    Regulatory sensitivity (retail IRB):
        w_reg = 0.03*(1-e^{35*PD})/(1-e^{-35})
              + 0.16*(1-e^{-35*PD})/(1-e^{-35})

    Conditional default prob:
        Pr(x) = Phi( (Phi^{-1}(PD) - w*Phi^{-1}(q)) / sqrt(1-w^2) )

    Capital req % of EAD:
        C% = ( Pr(x) - PD ) * LGD
    """

    @staticmethod
    def regulatory_w(pd: float) -> float:
        e35 = np.exp(-35.0)
        w   = (0.03 * (1 - np.exp( 35.0 * pd)) / (1 - e35) +
               0.16 * (1 - np.exp(-35.0 * pd)) / (1 - e35))
        return float(abs(w))

    @staticmethod
    def cond_prob(pd: float, w: float, q: float = 0.999) -> float:
        if pd <= 0 or pd >= 1:
            return float(pd)
        w   = min(w, 0.9999)
        num = stats.norm.ppf(pd) - w * stats.norm.ppf(q)
        den = np.sqrt(max(1e-12, 1 - w ** 2))
        return float(stats.norm.cdf(num / den))

    @staticmethod
    def capital_pct(pd: float, w: float, lgd: float, q: float = 0.999) -> float:
        return (BaselCapital.cond_prob(pd, w, q) - pd) * lgd

    @classmethod
    def compute_portfolio(cls, loans: list) -> pd.DataFrame:
        rows = []
        for loan in loans:
            pd_val = loan["pd"]
            lgd    = loan["lgd"]
            w_econ = loan["alpha"]              # economic w = factor loading
            w_reg  = cls.regulatory_w(pd_val)   # Basel formula

            cp_econ = cls.cond_prob(pd_val, w_econ)
            cp_reg  = cls.cond_prob(pd_val, w_reg)

            rows.append(dict(
                pd                    = pd_val,
                lgd                   = lgd,
                ead                   = loan["ead"],
                economic_sensitivity  = w_econ,
                regulatory_sensitivity= w_reg,
                economic_cond_prob    = cp_econ,
                regulatory_cond_prob  = cp_reg,
                expected_loss         = pd_val * lgd,
                economic_max_loss     = cp_econ * lgd,
                regulatory_max_loss   = cp_reg  * lgd,
                economic_capital      = (cp_econ - pd_val) * lgd,
                regulatory_capital    = (cp_reg  - pd_val) * lgd,
            ))
        return pd.DataFrame(rows)
