"""Intrinsic dimension of a representation space (wraps scikit-dimension).

ID estimators disagree: `intrinsic_dim(method="all")` returns a panel so the
spread can be reported, and `mode="local"` gives pointwise estimates.
"""

from __future__ import annotations

import numpy as np

_METHODS = {
    "twonn": "TwoNN",
    "mle": "MLE",
    "lpca": "lPCA",
    "danco": "DANCo",
    "corrint": "CorrInt",
    "fishers": "FisherS",
    "knn": "KNN",
    "mom": "MOM",
    "mada": "MADA",
    "mind_ml": "MiND_ML",
    "tle": "TLE",
    "ess": "ESS",
}

DEFAULT_PANEL = ("twonn", "mle", "lpca", "corrint")


def _estimator(method: str, **kw):
    import skdim

    try:
        cls = getattr(skdim.id, _METHODS[method.lower()])
    except KeyError:
        raise ValueError(f"unknown ID method {method!r}; choose from {sorted(_METHODS)}")
    return cls(**kw)


def intrinsic_dim(
    X: np.ndarray,
    method: str = "twonn",
    mode: str = "global",
    n_neighbors: int = 32,
    **kw,
):
    """Intrinsic dimension of a point cloud.

    method : one of twonn, mle, lpca, danco, corrint, fishers, knn, mom,
             mada, mind_ml, tle, ess, or "all" for a panel (dict of floats).
    mode   : "global" -> float; "local" -> (n,) array of pointwise estimates
             computed on n_neighbors-sized neighborhoods.
    """
    X = np.asarray(X, dtype=np.float64)
    if method == "all":
        out = {}
        for m in DEFAULT_PANEL:
            try:
                out[m] = intrinsic_dim(X, method=m, mode=mode, n_neighbors=n_neighbors)
            except Exception as e:  # some estimators fail on degenerate inputs
                out[m] = float("nan")
        return out
    est = _estimator(method, **kw)
    if mode == "global":
        return float(est.fit(X).dimension_)
    if mode == "local":
        est.fit_pw(X, n_neighbors=min(n_neighbors, len(X) - 1), n_jobs=1)
        return np.asarray(est.dimension_pw_)
    raise ValueError("mode must be 'global' or 'local'")


def id_profile(clouds: dict[str, np.ndarray], method: str = "twonn") -> dict[str, float]:
    """ID across a trajectory (e.g. layers or checkpoints): {name: ID}."""
    return {name: intrinsic_dim(x, method=method) for name, x in clouds.items()}
