"""Optional joblib parallelism.

``pmap(n_jobs, func, arglist)`` maps ``func(*args)`` over a list of argument
tuples; ``n_jobs=1`` runs sequentially without importing joblib.
``prefer="threads"`` uses a thread pool (no pickling of large arguments), which
pays off when the task body releases the GIL. Results are identical either way.
"""

from __future__ import annotations

from contextlib import nullcontext


def _parallel(n_jobs, prefer, **kw):
    from joblib import Parallel

    return Parallel(n_jobs=n_jobs, prefer=prefer, **kw)


def _inner_limits(n_jobs, prefer):
    """On the thread path, cap BLAS threads at cpu_count // n_jobs."""
    if prefer != "threads":
        return nullcontext()
    try:
        import os

        from joblib import effective_n_jobs
        from threadpoolctl import threadpool_limits

        nj = max(int(effective_n_jobs(n_jobs)), 1)
        return threadpool_limits(max(1, (os.cpu_count() or 1) // nj),
                                 user_api="blas")
    except Exception:  # pragma: no cover - threadpoolctl unavailable
        return nullcontext()


def pmap(n_jobs: int, func, arglist, prefer: str | None = None):
    arglist = list(arglist)
    if n_jobs == 1 or len(arglist) <= 1:
        return [func(*a) for a in arglist]
    from joblib import delayed

    with _inner_limits(n_jobs, prefer):
        return _parallel(n_jobs, prefer)(delayed(func)(*a) for a in arglist)


def pmap_progress(n_jobs: int, func, arglist, cb=None,
                  prefer: str | None = None):
    """Like ``pmap``, calling ``cb(done, total)`` after each finished task.

    Progress follows submission order. ``prefer`` is None (joblib default:
    loky processes) or ``"threads"``.
    """
    arglist = list(arglist)
    total = len(arglist)
    if n_jobs == 1 or total <= 1:
        out = []
        for k, a in enumerate(arglist):
            out.append(func(*a))
            if cb:
                cb(k + 1, total)
        return out
    from joblib import delayed

    with _inner_limits(n_jobs, prefer):
        try:
            gen = _parallel(n_jobs, prefer, return_as="generator")(
                delayed(func)(*a) for a in arglist)
        except (TypeError, ValueError):  # joblib < 1.3: no streaming
            out = _parallel(n_jobs, prefer)(delayed(func)(*a) for a in arglist)
            if cb:
                cb(total, total)
            return out
        out = []
        for k, r in enumerate(gen):
            out.append(r)
            if cb:
                cb(k + 1, total)
        return out
