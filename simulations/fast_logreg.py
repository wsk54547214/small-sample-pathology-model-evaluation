from __future__ import annotations

import numpy as np


def fit_l2_logreg_newton(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    sample_weight: np.ndarray | None = None,
    max_iter: int = 25,
    tol: float = 1e-8,
) -> tuple[float, np.ndarray]:
    """Fast exact damped-Newton L2-regularized Logistic Regression matching sklearn LogisticRegression(C=C).

    Minimizes: sum_i w_i * [-y_i * eta_i + log(1 + exp(eta_i))] + 0.5/C * ||beta||_2^2
    where eta_i = X_i @ beta + intercept (intercept is unpenalized).
    """
    n, p = X.shape
    if sample_weight is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(sample_weight, dtype=float)

    # Filter strictly positive weights to eliminate zero-weight multiplications
    pos_mask = w > 0.0
    Xp = X[pos_mask]
    yp = y[pos_mask].astype(float)
    wp = w[pos_mask]

    inv_C = 1.0 / float(C)
    # Parameter vector theta = [intercept, beta_0, ..., beta_{p-1}]
    theta = np.zeros(p + 1, dtype=float)
    Xb = np.empty((Xp.shape[0], p + 1), dtype=float)
    Xb[:, 0] = 1.0
    Xb[:, 1:] = Xp

    reg_diag = np.empty(p + 1, dtype=float)
    reg_diag[0] = 0.0
    reg_diag[1:] = inv_C

    def _obj(th: np.ndarray) -> float:
        eta = Xb @ th
        # Stable log(1 + exp(eta))
        log1p = np.where(eta > 0.0, eta + np.log1p(np.exp(-eta)), np.log1p(np.exp(eta)))
        loss = float(np.dot(wp, log1p - yp * eta))
        return loss + 0.5 * inv_C * float(np.dot(th[1:], th[1:]))

    cur_loss = _obj(theta)
    eye_reg = np.diag(reg_diag)

    for _ in range(max_iter):
        eta = np.clip(Xb @ theta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        grad = Xb.T @ (wp * (prob - yp))
        grad[1:] += inv_C * theta[1:]

        if float(np.max(np.abs(grad))) < tol:
            break

        w_hess = wp * prob * (1.0 - prob)
        H = (Xb.T * w_hess) @ Xb + eye_reg
        # Tiny jitter only on intercept/diagonal if near-singular in extreme small samples
        H[0, 0] += 1e-12
        step = np.linalg.solve(H, grad)

        alpha = 1.0
        dec = float(np.dot(grad, step))
        while alpha > 1e-4:
            cand = theta - alpha * step
            cand_loss = _obj(cand)
            if cand_loss <= cur_loss - 1e-4 * alpha * dec:
                theta = cand
                cur_loss = cand_loss
                break
            alpha *= 0.5
        else:
            theta = theta - alpha * step
            cur_loss = _obj(theta)

        if float(np.max(np.abs(alpha * step))) < tol:
            break

    return float(theta[0]), theta[1:].copy()


def predict_proba_l2(X: np.ndarray, intercept: float, coef: np.ndarray) -> np.ndarray:
    eta = np.clip(X @ coef + intercept, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-eta))


def run_deterministic_unit_tests() -> dict[str, float | bool]:
    """Deterministic unit tests verifying exact parity against sklearn LogisticRegression and speedup."""
    import time
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(20261116)
    max_prob_diffs = []
    max_coef_diffs = []

    for trial_seed, C_val, use_multinomial_w in [
        (1, 1.0, False),
        (2, 1.0, True),
        (3, 0.25, True),
        (4, 5.0, True),
    ]:
        n, p = 150, 12
        X_tr = rng.normal(size=(n, p))
        y_tr = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.8 * X_tr[:, 0] - 0.6 * X_tr[:, 1]))))
        X_te = rng.normal(size=(80, p))
        w = rng.multinomial(n, np.ones(n) / n).astype(float) if use_multinomial_w else np.ones(n, dtype=float)

        sk = LogisticRegression(C=C_val, solver="lbfgs", tol=1e-10, max_iter=1000)
        sk.fit(X_tr, y_tr, sample_weight=w)
        p_sk = sk.predict_proba(X_te)[:, 1]

        b0, b = fit_l2_logreg_newton(X_tr, y_tr, C=C_val, sample_weight=w, max_iter=40, tol=1e-10)
        p_fast = predict_proba_l2(X_te, b0, b)

        max_prob_diffs.append(float(np.max(np.abs(p_sk - p_fast))))
        max_coef_diffs.append(float(max(abs(sk.intercept_[0] - b0), np.max(np.abs(sk.coef_[0] - b)))))

    # Benchmark 1,000 fits of N=150, p=12 with multinomial weights
    X_bm = rng.normal(size=(150, 12))
    y_bm = rng.binomial(1, 0.5, size=150)
    w_bm = rng.multinomial(150, np.ones(150) / 150).astype(float)

    t0 = time.perf_counter()
    for _ in range(400):
        sk = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
        sk.fit(X_bm, y_bm, sample_weight=w_bm)
    t_sk = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(400):
        fit_l2_logreg_newton(X_bm, y_bm, C=1.0, sample_weight=w_bm)
    t_fast = time.perf_counter() - t0

    return {
        "max_prob_diff": max(max_prob_diffs),
        "max_coef_diff": max(max_coef_diffs),
        "parity_pass": bool(max(max_prob_diffs) < 1e-6 and max(max_coef_diffs) < 1e-5),
        "sklearn_400fits_sec": round(t_sk, 4),
        "newton_400fits_sec": round(t_fast, 4),
        "speedup_x": round(t_sk / max(t_fast, 1e-6), 2),
    }
