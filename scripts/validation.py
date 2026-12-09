"""Avito ranking metric and expanding-window validation on days 2, 3 and 4."""
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .pack_submission import CANDIDATE_KEY, CUTOFF
else:
    from pack_submission import CANDIDATE_KEY, CUTOFF


def ndcg_per_search(data: pd.DataFrame, scores: Sequence[float]) -> pd.Series:
    """Return NDCG@10 by search_id, omitting searches with zero ideal DCG.

    Scores follow data row order. A pandas Series must also match its index.
    """
    if isinstance(scores, pd.Series) and not scores.index.equals(data.index):
        raise ValueError("Score index must match the candidate rows")
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(data),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite score per row")
    rows = data[[*CANDIDATE_KEY, "target"]].copy()
    for key in CANDIDATE_KEY:
        rows[key] = rows[key].astype("string")
        if rows[key].isna().any() or rows[key].eq("").any():
            raise ValueError(f"Missing {key}")
    if rows.duplicated(CANDIDATE_KEY).any() or not rows.target.isin([0, 1, 3]).all():
        raise ValueError("Expected unique candidates and targets in {0, 1, 3}")
    rows["score"] = values

    def discounted_sum(ranked: pd.DataFrame) -> pd.Series:
        position = ranked.groupby("search_id", sort=False).cumcount() + 1
        top = position.le(CUTOFF)
        gain = ranked.loc[top, "target"] / np.log2(position[top] + 1)
        return gain.groupby(ranked.loc[top, "search_id"], sort=False).sum()

    predicted = rows.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    ideal = rows.sort_values(["search_id", "target"], ascending=[True, False])
    denominator = discounted_sum(ideal)
    active = denominator[denominator.gt(0)]
    return (discounted_sum(predicted).reindex(active.index) / active).rename("ndcg10")


def ndcg_at_10(data: pd.DataFrame, scores: Sequence[float]) -> float:
    """Official mean, or NaN when there are no searches with an action."""
    return float(ndcg_per_search(data, scores).mean())


def temporal_folds(data: pd.DataFrame, validation_days=(2, 3, 4)) -> Iterator:
    """Yield (validation day, training positions, validation positions) for iloc."""
    days = data["day"]
    if not days.isin(range(5)).all() or data.search_id.isna().any():
        raise ValueError("Expected train days 0 through 4 and complete search IDs")
    if data.groupby("search_id", sort=False).day.nunique().gt(1).any():
        raise ValueError("A search_id spans multiple days")
    validation_days = tuple(validation_days)
    if not validation_days or len(set(validation_days)) != len(validation_days):
        raise ValueError("Select one or more distinct validation days")
    for day in validation_days:
        if day not in (2, 3, 4):
            raise ValueError("Validation day must be 2, 3 or 4")
        training = np.flatnonzero(days.lt(day - 1))
        validation = np.flatnonzero(days.eq(day))
        if not len(training) or not len(validation):
            raise ValueError(f"Empty partition for day {day}")
        yield day, training, validation


def cross_validate(data: pd.DataFrame, fit_predict: Callable, validation_days=(2, 3, 4)):
    """Call fit_predict(train_with_target, validation_without_target) afresh per fold.

    Return (out-of-fold candidate scores with keys and day, per-day and pooled metrics).
    Fit all learned preprocessing inside the callback using its training partition.
    """
    predictions, metrics = [], []
    for day, train_idx, val_idx in temporal_folds(data, validation_days):
        validation = data.iloc[val_idx]
        scores = fit_predict(data.iloc[train_idx], validation.drop(columns="target"))
        by_search = ndcg_per_search(validation, scores)
        predictions.append(validation[[*CANDIDATE_KEY, "day"]].assign(score=np.asarray(scores)))
        metrics.append((str(day), by_search))
    pooled = pd.concat([values for _, values in metrics])
    summary = pd.DataFrame(
        [(name, len(values), values.mean()) for name, values in [*metrics, ("all", pooled)]],
        columns=["day", "active_searches", "ndcg10"],
    )
    return pd.concat(predictions), summary


if __name__ == "__main__":
    train = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/processed/train.parquet",
                            columns=[*CANDIDATE_KEY, "day", "target", "pctr"])
    _, report = cross_validate(train, lambda training, candidates: candidates.pctr)
    print(report.to_string(index=False))
