"""Synthetic reproducibility demo for small-sample computational pathology model evaluation."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = REPO_ROOT / "simulations"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from inference_methods import paired_delong_test  # noqa: E402
from wp10_decision_framework import _worker_wp10_cell  # noqa: E402


def demo_target_a(seed: int = 20261207, n_sims: int = 300, n: int = 200, rho: float = 0.60) -> dict:
    """Miniature Target A null calibration (fixed correlated scores, alpha = 0.05)."""
    rng = np.random.default_rng(seed)
    mu = float(math.sqrt(2.0) * norm.ppf(0.75))
    chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    n_pos = n // 2
    n_neg = n - n_pos
    reject_delong = 0
    for _ in range(n_sims):
        zn = rng.standard_normal((n_neg, 2)) @ chol.T
        zp = rng.standard_normal((n_pos, 2)) @ chol.T + mu
        y = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
        sa = np.concatenate([zp[:, 0], zn[:, 0]])
        sb = np.concatenate([zp[:, 1], zn[:, 1]])
        dl = paired_delong_test(y, sa, sb, contrast="B_minus_A")
        reject_delong += int(float(dl["p"]) < 0.05)
    return {
        "n_sims": n_sims,
        "n_patients": n,
        "rho": rho,
        "contrast_definition": "AUC_B_minus_AUC_A",
        "paired_delong_type1_error": round(reject_delong / n_sims, 4),
    }


def demo_target_b_and_anova(seed: int = 20261208, n_train: int = 200, n_test: int = 200) -> dict:
    """Miniature Target B crossed ANOVA variance decomposition (null symmetric p=4 vs 4) + T0E1 vs T1E1 demo."""
    rng = np.random.default_rng(seed)
    n_tr_draws, n_te_draws = 30, 20
    p = 4
    w_true = np.array([0.6, -0.4, 0.3, -0.2])

    def _draw_xy(n_s: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.standard_normal((n_s, p))
        logits = x @ w_true
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))
        return x, y

    models_a, models_b = [], []
    for _ in range(n_tr_draws):
        xtr, ytr = _draw_xy(n_train)
        idx_a = np.arange(p)
        ma = LogisticRegression(C=1.0, solver="lbfgs").fit(xtr[:, idx_a], ytr)
        mb = LogisticRegression(C=0.2, solver="lbfgs").fit(xtr[:, idx_a], ytr)
        models_a.append(ma)
        models_b.append(mb)

    test_sets = [_draw_xy(n_test) for _ in range(n_te_draws)]
    deltas = np.zeros((n_tr_draws, n_te_draws), dtype=float)
    for i, (ma, mb) in enumerate(zip(models_a, models_b)):
        for j, (xte, yte) in enumerate(test_sets):
            pa = ma.predict_proba(xte)[:, 1]
            pb = mb.predict_proba(xte)[:, 1]
            deltas[i, j] = roc_auc_score(yte, pb) - roc_auc_score(yte, pa)

    grand = deltas.mean()
    row_eff = deltas.mean(axis=1, keepdims=True) - grand
    col_eff = deltas.mean(axis=0, keepdims=True) - grand
    resid = deltas - grand - row_eff - col_eff
    ms_tr = float(n_te_draws * np.sum(row_eff ** 2) / (n_tr_draws - 1))
    ms_te = float(n_tr_draws * np.sum(col_eff ** 2) / (n_te_draws - 1))
    ms_e = float(np.sum(resid ** 2) / ((n_tr_draws - 1) * (n_te_draws - 1)))
    var_tr = max((ms_tr - ms_e) / n_te_draws, 0.0)
    var_te = max((ms_te - ms_e) / n_tr_draws, 0.0)
    var_int = max(ms_e, 0.0)
    tot = var_tr + var_te + var_int

    xtr0, ytr0 = _draw_xy(n_train)
    xte0, yte0 = _draw_xy(n_test)
    ma0 = LogisticRegression(C=1.0, solver="lbfgs").fit(xtr0, ytr0)
    mb0 = LogisticRegression(C=0.2, solver="lbfgs").fit(xtr0, ytr0)
    dl_t0e1 = paired_delong_test(yte0, ma0.predict_proba(xte0)[:, 1], mb0.predict_proba(xte0)[:, 1], contrast="B_minus_A")

    b_rep = 60
    boot_t1e1 = np.empty(b_rep, dtype=float)
    for b in range(b_rep):
        itr = rng.integers(0, n_train, size=n_train)
        ite = rng.integers(0, n_test, size=n_test)
        while len(np.unique(ytr0[itr])) < 2 or len(np.unique(yte0[ite])) < 2:
            itr = rng.integers(0, n_train, size=n_train)
            ite = rng.integers(0, n_test, size=n_test)
        mab = LogisticRegression(C=1.0, solver="lbfgs").fit(xtr0[itr], ytr0[itr])
        mbb = LogisticRegression(C=0.2, solver="lbfgs").fit(xtr0[itr], ytr0[itr])
        boot_t1e1[b] = roc_auc_score(yte0[ite], mbb.predict_proba(xte0[ite])[:, 1]) - roc_auc_score(
            yte0[ite], mab.predict_proba(xte0[ite])[:, 1]
        )

    return {
        "contrast_definition": "AUC_B_minus_AUC_A",
        "anova_grid": f"{n_tr_draws}x{n_te_draws}={n_tr_draws * n_te_draws}",
        "var_train_pct": round(100.0 * var_tr / tot, 2),
        "var_test_pct": round(100.0 * var_te / tot, 2),
        "var_interaction_resid_pct": round(100.0 * var_int / tot, 2),
        "t0e1_delong_se": round(float(dl_t0e1["se"]), 4),
        "t1e1_crossed_boot_se": round(float(np.std(boot_t1e1, ddof=1)), 4),
    }


def demo_nested_c_ranking_stability(seed: int = 20261209, n: int = 180, n_evals: int = 20) -> dict:
    """Fixed-patient CV split-seed perturbation across 4 correlated synthetic encoders with nested 3-fold C."""
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.5, size=n)
    latent = (y - 0.5) * 1.1 + rng.standard_normal(n) * 0.7
    encs = ["Enc_A", "Enc_B", "Enc_C", "Enc_D"]
    sig_strength = {"Enc_A": 0.68, "Enc_B": 0.67, "Enc_C": 0.65, "Enc_D": 0.60}
    feats = {e: latent[:, None] * sig_strength[e] + rng.standard_normal((n, 16)) * 0.9 for e in encs}
    c_grid = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]

    ranks = np.empty((n_evals, len(encs)), dtype=float)
    winners = []
    for s in range(n_evals):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + s)
        folds = list(skf.split(np.zeros(n), y))
        auc_map = {}
        for e in encs:
            x = feats[e]
            oof = np.zeros(n, dtype=float)
            for fi, (tr, te) in enumerate(folds):
                in_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + s * 10 + fi)
                best_c, best_ll = 1.0, np.inf
                for cv_c in c_grid:
                    lls = []
                    for itr, iva in in_cv.split(np.zeros(len(tr)), y[tr]):
                        sc = StandardScaler().fit(x[tr][itr])
                        clf = LogisticRegression(C=cv_c, max_iter=500).fit(sc.transform(x[tr][itr]), y[tr][itr])
                        pv = np.clip(clf.predict_proba(sc.transform(x[tr][iva]))[:, 1], 1e-6, 1 - 1e-6)
                        lls.append(float(log_loss(y[tr][iva], pv, labels=[0, 1])))
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls))
                        best_c = cv_c
                sc_o = StandardScaler().fit(x[tr])
                clf_o = LogisticRegression(C=best_c, max_iter=500).fit(sc_o.transform(x[tr]), y[tr])
                oof[te] = clf_o.predict_proba(sc_o.transform(x[te]))[:, 1]
            auc_map[e] = float(roc_auc_score(y, oof))
        order = sorted(encs, key=lambda k: auc_map[k], reverse=True)
        winners.append(order[0])
        ranks[s] = [order.index(e) + 1 for e in encs]

    taus = [
        float(kendalltau(ranks[i], ranks[j]).statistic)
        for i in range(n_evals)
        for j in range(i + 1, n_evals)
    ]
    top_counts = {e: winners.count(e) for e in sorted(set(winners))}
    modal_enc = max(top_counts, key=lambda k: top_counts[k])
    return {
        "n_fixed_patients": n,
        "n_cv_seed_repeats": n_evals,
        "modal_top1_encoder": modal_enc,
        "top1_selection_freq_pct": round(100.0 * top_counts[modal_enc] / n_evals, 1),
        "mean_pairwise_kendall_tau": round(float(np.mean(taus)), 4),
    }


def demo_rule_tradeoff(seed: int = 20261122, n_sims: int = 120) -> dict:
    """Miniature illustration calling the exact WP10 Rule A/B/C/D worker on S1 Null & S3 Modest (+0.025)."""
    s1_rows = _worker_wp10_cell(("S1_Null_Equal", [0.72, 0.72, 0.72, 0.72], 200, 0.50, 0.60, n_sims, 5, 0.01, 0.005, seed + 100))
    s3_rows = _worker_wp10_cell(("S3_Modest_Complex", [0.72, 0.745, 0.73, 0.72], 200, 0.50, 0.60, n_sims, 5, 0.01, 0.005, seed + 2100))
    by_s1 = {r["Rule"]: r for r in s1_rows}
    by_s3 = {r["Rule"]: r for r in s3_rows}
    return {
        "n_sims": n_sims,
        "n_patients": 200,
        "rho": 0.60,
        "contrast_definition": "AUC_Challenger_minus_AUC_Simple",
        "s1_null_rule_a_false_claim_pct": by_s1["RuleA_SingleSplit"]["False_Superiority_Claim_Pct"],
        "s1_null_rule_c_false_claim_pct": by_s1["RuleC_StrictRevert_m0.01"]["False_Superiority_Claim_Pct"],
        "s1_null_rule_d_false_claim_pct": by_s1["RuleD_Tiered_CandidateAware"]["False_Superiority_Claim_Pct"],
        "s3_modest_rule_c_best_challenger_carried_pct": by_s3["RuleC_StrictRevert_m0.01"]["Best_Challenger_Carried_Pct"],
        "s3_modest_rule_d_adopt_pct": by_s3["RuleD_Tiered_CandidateAware"]["Adopt_Complex_Pct"],
        "s3_modest_rule_d_retain_candidate_pct": by_s3["RuleD_Tiered_CandidateAware"]["Retain_Candidate_Pct"],
        "s3_modest_rule_d_best_challenger_carried_pct": by_s3["RuleD_Tiered_CandidateAware"]["Best_Challenger_Carried_Pct"],
        "note": "Runs exact WP10 Bonferroni threshold + tiered Rule D decision logic at n_sims=120; run simulations/wp10_decision_framework.py --mode formal for the full 2,000-sim/cell Table S3.",
    }


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent / "synthetic_demo_smoke_output.json"
    res = {
        "status": "OK",
        "target_a_demo": demo_target_a(),
        "target_b_anova_demo": demo_target_b_and_anova(),
        "nested_c_stability_demo": demo_nested_c_ranking_stability(),
        "decision_tradeoff_demo": demo_rule_tradeoff(),
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
