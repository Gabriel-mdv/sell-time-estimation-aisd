"""Phase 3e helpers: executable proofs of split isolation and leakage-free features.

Each function returns evidence (counts, mismatching columns) rather than a bare
boolean, so the notebook can display it and the tests can assert on it.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Iterable

import numpy as np
import pandas as pd

KEY = ["product", "market_id", "observed_date", "horizon"]


def row_hash(frame: pd.DataFrame, columns: Iterable[str] = KEY) -> pd.Series:
    """Stable md5 of each row's identity (independent of row order and Python's hash seed)."""
    joined = frame[list(columns)].astype(str).agg("|".join, axis=1)
    return joined.map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())


def hash_bucket(keys: Iterable[str], n_buckets: int = 5) -> np.ndarray:
    """Deterministic bucket per key (e.g. market) for group-disjoint hold-outs."""
    return np.array([int(hashlib.md5(str(k).encode("utf-8")).hexdigest(), 16) % n_buckets for k in keys])


def split_integrity(split) -> pd.DataFrame:
    """Every isolation property of a chronological split, as a table of checks."""
    tr, va, te = split.train, split.validation, split.test
    d = {name: set(f["observed_date"]) for name, f in (("train", tr), ("validation", va), ("test", te))}
    h = {name: set(row_hash(f)) for name, f in (("train", tr), ("validation", va), ("test", te))}
    checks = [
        ("last train origin < first validation origin", tr.observed_date.max() < va.observed_date.min()),
        ("last validation origin < first test origin", va.observed_date.max() < te.observed_date.min()),
        ("every train label dated on or before train_end", bool(tr.target_date.le(split.train_end).all())),
        ("every validation label dated on or before validation_end", bool(va.target_date.le(split.validation_end).all())),
        ("no train label falls inside the validation or test period", bool(tr.target_date.max() < va.observed_date.min())),
        ("no validation label falls inside the test period", bool(va.target_date.max() < te.observed_date.min())),
        ("origin dates disjoint across partitions", not (d["train"] & d["validation"] or d["train"] & d["test"] or d["validation"] & d["test"])),
        ("row-identity hashes disjoint across partitions", not (h["train"] & h["validation"] or h["train"] & h["test"] or h["validation"] & h["test"])),
        ("every label strictly after its origin", bool(pd.concat([tr, va, te]).eval("target_date > observed_date").all())),
    ]
    return pd.DataFrame(checks, columns=["check", "passed"])


def perturb_future(clean: pd.DataFrame, cut, seed: int = 0) -> pd.DataFrame:
    """Scramble everything observed after ``cut``: random price factors, dropped rows, injected rows."""
    rng = np.random.default_rng(seed)
    cut = pd.Timestamp(cut)
    past, future = clean[clean.observed_date <= cut], clean[clean.observed_date > cut].copy()
    future["price"] = (future["price"] * rng.uniform(0.3, 3.0, len(future))).round()
    future = future.sample(frac=0.7, random_state=seed)                      # drop 30 % of future rows
    extra = future.sample(frac=0.3, random_state=seed + 1).copy()            # inject rows on new dates
    extra["observed_date"] = extra["observed_date"] + pd.Timedelta(days=1)
    out = pd.concat([past, future, extra]).drop_duplicates(["product", "market_id", "observed_date"])
    return out.sort_values(["product", "market_id", "observed_date"]).reset_index(drop=True)


def _compare(a: pd.DataFrame, b: pd.DataFrame, columns: list[str]) -> list[str]:
    m = a[KEY + columns].merge(b[KEY + columns], on=KEY, suffixes=("_a", "_b"))
    bad = []
    for c in columns:
        x, y = m[f"{c}_a"].to_numpy(float), m[f"{c}_b"].to_numpy(float)
        if not np.allclose(x, y, equal_nan=True, rtol=0, atol=1e-9):
            bad.append(c)
    return bad


def future_invariance(build: Callable[[pd.DataFrame], pd.DataFrame], clean: pd.DataFrame, cut, columns: list[str],
                      seed: int = 0) -> dict:
    """Rebuild features after scrambling the future; features of origins <= cut must not change."""
    cut = pd.Timestamp(cut)
    a = build(clean)
    b = build(perturb_future(clean, cut, seed))
    a, b = a[a.observed_date <= cut], b[b.observed_date <= cut]
    shared = a[KEY].merge(b[KEY], on=KEY)
    return {"rows_compared": int(len(shared)), "changed_columns": _compare(a, b, columns)}


def truncation_check(build: Callable[[pd.DataFrame], pd.DataFrame], clean: pd.DataFrame, dates, columns: list[str]) -> dict:
    """Recompute features for each date from data truncated at that date; they must equal the full-data features.

    ``build`` must be label-free (e.g. history features with a constant horizon): a label needs the
    future by definition, so only the inputs can be checked this way.
    """
    full = build(clean)
    bad, n = set(), 0
    for d in pd.to_datetime(list(dates)):
        trunc = build(clean[clean.observed_date <= d])
        a, b = full[full.observed_date == d], trunc[trunc.observed_date == d]
        n += len(a[KEY].merge(b[KEY], on=KEY))
        bad.update(_compare(a, b, columns))
    return {"rows_compared": n, "changed_columns": sorted(bad)}
