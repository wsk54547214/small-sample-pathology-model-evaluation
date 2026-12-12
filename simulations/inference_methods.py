from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    return rankdata(x, method="average")


def _sign_and_label(contrast: str) -> tuple[float, str]:
    if contrast == "A_minus_B":
        return 1.0, "AUC_A - AUC_B"
    if contrast == "B_minus_A":
        return -1.0, "AUC_B - AUC_A"
    raise ValueError(f"Unsupported contrast direction: {contrast!r}. Expected 'A_minus_B' or 'B_minus_A'.")


def paired_delong_test(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    contrast: str = "A_minus_B",
) -> dict[str, float | str]:
    """Exact paired DeLong test via Sun & Xu (2014) placement values.

    By default returns delta = AUC(s_a) - AUC(s_b) (`contrast='A_minus_B'`), matching
    Target A's binormal generator (`AUC_B = AUC_A - delta_auc`). Pass `contrast='B_minus_A'`
    for AUC(s_b) - AUC(s_a). Both signed estimates are always included for clarity.
    """
    sign, label = _sign_and_label(contrast)
    y = np.asarray(y, dtype=int)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        return {
            "auc_a": np.nan,
            "auc_b": np.nan,
            "delta": np.nan,
            "delta_A_minus_B": np.nan,
            "delta_B_minus_A": np.nan,
            "contrast_definition": label,
            "se": np.nan,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "p": np.nan,
        }

    scores = np.vstack([np.asarray(s_a, dtype=float), np.asarray(s_b, dtype=float)])  # (2, m+n)
    order_pos = np.concatenate([scores[:, pos_mask], scores[:, neg_mask]], axis=1)

    tx = np.empty((2, m + n), dtype=float)
    for r in range(2):
        tx[r, :m] = _compute_midrank(order_pos[r, :m])
        ty = _compute_midrank(order_pos[r, m:])
        tz = _compute_midrank(order_pos[r, :])
        v10 = (tz[:m] - tx[r, :m]) / n
        v01 = 1.0 - (tz[m:] - ty) / m
        if r == 0:
            v10_a, v01_a = v10, v01
        else:
            v10_b, v01_b = v10, v01

    auc_a = float(v10_a.mean())
    auc_b = float(v10_b.mean())
    delta_a_minus_b = auc_a - auc_b
    delta = sign * delta_a_minus_b

    V10 = np.vstack([v10_a, v10_b])
    V01 = np.vstack([v01_a, v01_b])
    S10 = np.cov(V10, ddof=1)
    S01 = np.cov(V01, ddof=1)
    S = S10 / m + S01 / n

    var_delta = float(max(S[0, 0] + S[1, 1] - 2.0 * S[0, 1], 0.0))
    se = float(np.sqrt(var_delta))
    if se <= 1e-12:
        p = 1.0 if abs(delta) <= 1e-12 else 0.0
        ci_lo, ci_hi = delta, delta
    else:
        z = delta / se
        p = float(2.0 * norm.sf(abs(z)))
        ci_lo = float(delta - 1.95996398454 * se)
        ci_hi = float(delta + 1.95996398454 * se)

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": delta,
        "delta_A_minus_B": delta_a_minus_b,
        "delta_B_minus_A": -delta_a_minus_b,
        "contrast_definition": label,
        "se": se,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p": p,
    }


def auc_batch_sorted(y_mat: np.ndarray, s_mat: np.ndarray) -> np.ndarray:
    """Vectorized Mann-Whitney AUROC over rows (B, n) with exact average midranks for ties."""
    y_mat = np.asarray(y_mat, dtype=float)
    s_mat = np.asarray(s_mat, dtype=float)
    B, n = s_mat.shape
    ranks = rankdata(s_mat, method="average", axis=1)
    n1 = y_mat.sum(axis=1)
    n0 = n - n1
    denom = n1 * n0
    sum_ranks = (ranks * y_mat).sum(axis=1)
    out = np.full(B, np.nan, dtype=float)
    ok = denom > 0
    out[ok] = (sum_ranks[ok] - n1[ok] * (n1[ok] + 1.0) / 2.0) / denom[ok]
    return out


def paired_bootstrap_fixed(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    stratified: bool = False,
    contrast: str = "A_minus_B",
) -> dict[str, float | str]:
    """Vectorized patient-level paired percentile bootstrap for fixed scores s_a, s_b."""
    sign, label = _sign_and_label(contrast)
    y = np.asarray(y, dtype=int)
    s_a = np.asarray(s_a, dtype=float)
    s_b = np.asarray(s_b, dtype=float)
    n = len(y)

    if stratified:
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        b_pos = rng.choice(pos_idx, size=(n_boot, len(pos_idx)), replace=True)
        b_neg = rng.choice(neg_idx, size=(n_boot, len(neg_idx)), replace=True)
        idx = np.concatenate([b_pos, b_neg], axis=1)
    else:
        idx = rng.integers(0, n, size=(n_boot, n))

    yb = y[idx]
    da = auc_batch_sorted(yb, s_a[idx])
    db = auc_batch_sorted(yb, s_b[idx])
    deltas = sign * (da - db)
    deltas = deltas[np.isfinite(deltas)]
    if len(deltas) < 20:
        return {
            "contrast_definition": label,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "se_approx": np.nan,
            "p": np.nan,
        }

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
    return {
        "contrast_definition": label,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se_approx": float((hi - lo) / 3.91992796908),
        "se_emp": float(np.std(deltas, ddof=1)),
        "p": p_two,
        "rej_ci": float((lo > 0.0) or (hi < 0.0)),
    }


def evaluate_fixed_pair_fast(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    rho_legacy: float,
    contrast: str = "A_minus_B",
) -> dict[str, dict[str, float | str]]:
    """Exact matrix-kernel evaluation of Paired DeLong, plug-in approximation SE, Simple Boot, and Stratified Boot.

    Uses M_A[i,j] = I(s_A[pos_i] > s_A[neg_j]) + 0.5*I(==), matching exact Mann-Whitney placement values.
    """
    sign, label = _sign_and_label(contrast)
    y = np.asarray(y, dtype=int)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    m = len(pos_idx)
    k = len(neg_idx)
    n = m + k

    sa_p, sa_n = s_a[pos_idx], s_a[neg_idx]
    sb_p, sb_n = s_b[pos_idx], s_b[neg_idx]

    M_A = (sa_p[:, None] > sa_n[None, :]).astype(float) + 0.5 * (sa_p[:, None] == sa_n[None, :])
    M_B = (sb_p[:, None] > sb_n[None, :]).astype(float) + 0.5 * (sb_p[:, None] == sb_n[None, :])
    M_diff = sign * (M_A - M_B)

    # 1. Exact Paired DeLong from placement values V10 (row means) and V01 (col means)
    v10_a, v01_a = M_A.mean(axis=1), M_A.mean(axis=0)
    v10_b, v01_b = M_B.mean(axis=1), M_B.mean(axis=0)
    auc_a = float(v10_a.mean())
    auc_b = float(v10_b.mean())
    delta = sign * (auc_a - auc_b)

    S10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    S01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    S = S10 / m + S01 / k
    se_dl = float(np.sqrt(max(S[0, 0] + S[1, 1] - 2.0 * S[0, 1], 0.0)))
    if se_dl <= 1e-12:
        p_dl = 1.0 if abs(delta) <= 1e-12 else 0.0
        dl_lo, dl_hi = delta, delta
    else:
        p_dl = float(2.0 * norm.sf(abs(delta / se_dl)))
        dl_lo, dl_hi = float(delta - 1.95996398454 * se_dl), float(delta + 1.95996398454 * se_dl)

    # 2. Latent-correlation plug-in approximation
    lg = hanley_mcneil_paired_legacy(auc_a, auc_b, m, k, rho_legacy, contrast=contrast)

    # 3. Stratified Bootstrap (exact weighted Mann-Whitney bilinear form)
    w_pos_s = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot).astype(float)
    w_neg_s = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(float)
    deltas_st = np.sum((w_pos_s @ M_diff) * w_neg_s, axis=1) / float(m * k)
    st_lo, st_hi = np.percentile(deltas_st, [2.5, 97.5])
    st_p = float(min(1.0, 2.0 * min(np.mean(deltas_st <= 0.0), np.mean(deltas_st >= 0.0))))

    # 4. Simple Unstratified Bootstrap (multinomial across [pos..., neg...])
    w_all = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    w_pos_u = w_all[:, :m]
    w_neg_u = w_all[:, m:]
    denom_u = w_pos_u.sum(axis=1) * w_neg_u.sum(axis=1)
    ok_u = denom_u > 0.0
    deltas_si = np.sum((w_pos_u[ok_u] @ M_diff) * w_neg_u[ok_u], axis=1) / denom_u[ok_u]
    si_lo, si_hi = np.percentile(deltas_si, [2.5, 97.5])
    si_p = float(min(1.0, 2.0 * min(np.mean(deltas_si <= 0.0), np.mean(deltas_si >= 0.0))))

    return {
        "Paired_DeLong": {"contrast_definition": label, "delta": delta, "ci_lo": dl_lo, "ci_hi": dl_hi, "p": p_dl, "rej_ci": float(p_dl < 0.05)},
        "Boot_Simple": {"contrast_definition": label, "ci_lo": float(si_lo), "ci_hi": float(si_hi), "p": si_p, "rej_ci": float((si_lo > 0.0) or (si_hi < 0.0))},
        "Boot_Stratified": {"contrast_definition": label, "ci_lo": float(st_lo), "ci_hi": float(st_hi), "p": st_p, "rej_ci": float((st_lo > 0.0) or (st_hi < 0.0))},
        "Legacy_LatentRho": {"contrast_definition": label, "delta": float(lg["delta"]), "ci_lo": float(lg["ci_lo"]), "ci_hi": float(lg["ci_hi"]), "p": float(lg["p"]), "rej_ci": float(lg["p"] < 0.05)},
    }


def hanley_mcneil_paired_legacy(
    auc_a: float,
    auc_b: float,
    n_pos: int,
    n_neg: int,
    rho: float,
    contrast: str = "A_minus_B",
) -> dict[str, float | str]:
    """Use the Hanley-McNeil (1982) single-area SE at the mean AUROC.

    The plug-in uses within-class score correlation directly in place of
    area-estimate correlation. The paired method of Hanley and McNeil
    (1983) uses a separate conversion. Historical API names are retained."""
    sign, label = _sign_and_label(contrast)
    auc_m = float(np.clip(0.5 * (auc_a + auc_b), 1e-4, 1.0 - 1e-4))
    q1 = auc_m / (2.0 - auc_m)
    q2 = 2.0 * (auc_m ** 2) / (1.0 + auc_m)
    se_single = np.sqrt(
        max((auc_m * (1.0 - auc_m) + (n_pos - 1) * (q1 - auc_m ** 2) + (n_neg - 1) * (q2 - auc_m ** 2)) / max(n_pos * n_neg, 1), 1e-12)
    )
    se = float(np.sqrt(max(2.0 * (1.0 - rho), 1e-6)) * se_single)
    delta = sign * (auc_a - auc_b)
    p = float(2.0 * norm.sf(abs(delta / se)))
    return {
        "contrast_definition": label,
        "delta": delta,
        "se": se,
        "ci_lo": float(delta - 1.959964 * se),
        "ci_hi": float(delta + 1.959964 * se),
        "p": p,
    }
