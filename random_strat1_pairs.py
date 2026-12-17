"""random_strat1 (the v14 submission) plus error correction from clean pairs.

The only change to the submission: before the Markowitz solve, each stock's
ridge forecast gets the expected reversion of any cointegrated pair it is in.
Pairs are re-screened every day on past prices only, with Benjamini-Hochberg
controlling false discoveries across all 1,225 stock pairs.

Written after the competition as a post-mortem; this was never submitted. See
docs/05-validation-and-overfitting/false-discovery-postmortem.md.

    python eval.py --module random_strat1_pairs --start 1001 --end 1500

PAIR_FDR_LEVEL=none in the environment turns the correction off and admits every
pair with p < 0.05.
"""

import os

import numpy as np
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.adfvalues import mackinnonp

nInst = 51

LAMSET = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
DELTA = 1.0
ALPHA = 0.5
DEADBAND = 2000.0
MIN_HIST = 150
RANK = 5

_level = os.environ.get("PAIR_FDR_LEVEL", "0.01")
FDR_LEVEL = None if _level.lower() == "none" else float(_level)
RAW_ALPHA = 0.05    # threshold used only when FDR_LEVEL is None


def spread_p_values(spreads):
    """ADF p-value per column (constant, one lag), solved for all columns at once."""
    change = np.diff(spreads, axis=0)
    y, level, lagged = change[1:], spreads[1:-1], change[:-1]
    y, level, lagged = (a - a.mean(axis=0) for a in (y, level, lagged))
    ll, dd, ld = (level**2).sum(0), (lagged**2).sum(0), (level * lagged).sum(0)
    ly, dy = (level * y).sum(0), (lagged * y).sum(0)
    det = ll * dd - ld**2
    b_level = (dd * ly - ld * dy) / det
    b_lagged = (ll * dy - ld * ly) / det
    resid = y - b_level * level - b_lagged * lagged
    std_err = np.sqrt((resid**2).sum(0) / (len(y) - 3) * dd / det)
    return np.array([mackinnonp(t, regression="c", N=1) for t in b_level / std_err])


def admit(p_values):
    """Boolean mask of the pairs treated as really cointegrated."""
    if FDR_LEVEL is None:
        return p_values < RAW_ALPHA
    return multipletests(p_values, alpha=FDR_LEVEL, method="fdr_bh")[0]


def pair_forecast(prices):
    """Tomorrow's expected log return per instrument from pair reversion."""
    log_p = np.log(prices)
    first, second = np.triu_indices(len(log_p) - 1, k=1)
    first, second = first + 1, second + 1           # skip instrument 0 (ALGO)
    spreads = (log_p[second] - log_p[first]).T      # days x pairs, hedge ratio 1

    forecast = np.zeros(len(log_p))
    for k in np.flatnonzero(admit(spread_p_values(spreads))):
        gap = spreads[:, k] - spreads[:, k].mean()
        speed = (gap[:-1] @ np.diff(gap)) / (gap[:-1] @ gap[:-1])   # negative = reverts
        move = speed * gap[-1]
        forecast[second[k]] += move / 2             # each leg closes half the gap
        forecast[first[k]] -= move / 2
    return forecast


currentPos = np.zeros(nInst, dtype=int)


def getMyPosition(prcSoFar):
    global currentPos
    prc = np.asarray(prcSoFar, dtype=float)
    nins, nt = prc.shape

    # The universe size is 51 here, but the Finals dataset is separate and not
    # guaranteed to match. Reconcile the carried state before it is used in any
    # elementwise op against a length-nins array.
    if currentPos.shape[0] != nins:
        currentPos = np.zeros(nins, dtype=int)

    if nt < MIN_HIST:
        currentPos = np.zeros(nins, dtype=int)
        return currentPos

    # Degenerate inputs (a zero/negative price, a NaN) are caught by the guard
    # below; silence the intermediate warnings they raise on the way there.
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(prc), axis=1)
        vol = r.std(axis=1)
        vol[vol < 1e-9] = 1e-9
        z = r / vol[:, None]

    caps = np.full(nins, 10_000.0)
    caps[0] = 100_000.0
    price = prc[:, -1]

    # defensive: one degenerate price would corrupt the joint 51x51 fit
    if not (np.isfinite(z).all() and np.all(price > 0)):
        return currentPos

    # A crash is scored as an outright failure, so every matrix op below is
    # covered: hold yesterday's book rather than die on a degenerate fit.
    # np.linalg.svd raises LinAlgError on non-convergence, so it belongs here.
    try:
        X, Y = z[:, :-1], z[:, 1:]
        T = X.shape[1]
        if T < 2:
            return currentPos

        # LAMBDA-independent moments, computed once
        S = X @ X.T / T
        Syx = Y @ X.T / T
        Syy = Y @ Y.T / T
        zlast = z[:, -1]
        eye = np.eye(nins)

        pairs = pair_forecast(prc) / vol    # same z-score units as the ridge forecast
        acc = np.zeros(nins)
        got = 0
        for lam in LAMSET:
            A = Syx @ np.linalg.inv(S + lam * eye)

            # v10: truncate A to its top-RANK singular values. Guarded so a
            # small Finals universe (nins <= RANK) skips the truncation.
            if 0 < RANK < min(A.shape):
                U, sv, Vt = np.linalg.svd(A, full_matrices=False)
                A = (U[:, :RANK] * sv[:RANK]) @ Vt[:RANK]

            s = A @ zlast + pairs

            # residual covariance E E'/T with E = Y - A X, on the Grams above
            ASyxT = A @ Syx.T
            C = Syy - ASyxT - ASyxT.T + A @ S @ A.T

            # structured single-factor target using instrument 0's residual as
            # the factor. beta[i] = cov(E_i, e0)/var(e0) is C[:, 0]/C[0, 0].
            var0 = max(C[0, 0], 1e-12)
            beta = C[:, 0] / var0
            C_target = np.outer(beta, beta) * var0
            np.fill_diagonal(C_target, np.diag(C))

            C_used = (1 - ALPHA) * C + ALPHA * C_target

            # If every price is flat the residual covariance is all zeros and the
            # proportional ridge term vanishes with it, leaving a singular
            # matrix. Floor it so the solve is always well posed.
            reg = DELTA * float(np.diag(C_used).mean())
            if not np.isfinite(reg) or reg <= 0.0:
                reg = 1e-12

            wl = np.linalg.solve(C_used + reg * eye, s)
            n = np.linalg.norm(wl)
            if np.isfinite(n) and n > 0:
                acc += wl / n
                got += 1

        if got == 0:
            return currentPos
        w = acc / got
    except np.linalg.LinAlgError:
        return currentPos

    if not np.all(np.isfinite(w)):
        return currentPos

    # Sizing is unchanged from v9: full dollar cap in the direction of the
    # averaged solution, with DEADBAND hysteresis for commission control.
    tgtDollar = caps * np.sign(w)

    curDollar = currentPos * price
    trade = np.abs(tgtDollar - curDollar) >= DEADBAND
    newPos = np.where(trade, (tgtDollar / price).astype(int), currentPos)

    posLimits = (caps / price).astype(int)
    currentPos = np.clip(newPos, -posLimits, posLimits).astype(int)
    return currentPos
