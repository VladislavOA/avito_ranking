"""Compare raw pctr and two LambdaRank baselines on the same temporal folds."""
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.features import features
from scripts.validation import cross_validate


ROOT = Path(__file__).resolve().parents[2]
PARAMS = dict(objective="lambdarank", label_gain=[0, 1, 3],
              lambdarank_truncation_level=13, learning_rate=0.05,
              num_leaves=31, min_child_samples=100, n_estimators=400,
              random_state=42, n_jobs=6, deterministic=True,
              force_col_wise=True, verbosity=-1)


def rank_predict(train, candidates, blocks):
    return rank_matrices(train, features(train, blocks), features(candidates, blocks))


def rank_matrices(train, x, validation_x):
    train = train.sort_values(["search_id", "item_id"])
    labels = train.target.map({0: 0, 1: 1, 3: 2})
    sizes = train.groupby("search_id", sort=False).size().to_numpy()
    ranker = lgb.LGBMRanker(**PARAMS)
    ranker.fit(x.loc[train.index], labels, group=sizes)
    return pd.Series(ranker.predict(validation_x), index=validation_x.index)


def top_ten(oof):
    ranked = oof.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    top = ranked.groupby("search_id", sort=False).head(10)
    return {sid: tuple(items) for sid, items in top.groupby("search_id", sort=False).item_id}


def main():
    out = ROOT / "experiments" / "pctr_baselines"
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(ROOT / "data/processed/train.parquet",
                            columns=["search_id", "item_id", "day", "target", "pctr"])
    reports = []
    baseline_order = None
    for name, blocks in [("raw_pctr", []), ("rank_pctr", []), ("rank_context", ["pctr_context"])]:
        start = perf_counter()
        def predict(t, v):
            return v.pctr if name == "raw_pctr" else rank_predict(t, v, blocks)
        oof, report = cross_validate(train, predict)
        order = top_ten(oof)
        if baseline_order is None:
            baseline_order = order
        changed = pd.Series({sid: items != baseline_order[sid] for sid, items in order.items()})
        days = oof.drop_duplicates("search_id").set_index("search_id").day
        change_rates = changed.groupby(days).mean()
        report["changed_top10_vs_raw"] = [
            changed.mean() if d == "all" else change_rates[int(d)] for d in report.day
        ]
        oof.to_parquet(out / f"{name}.parquet", compression="zstd", index=False)
        report.insert(0, "model", name)
        report["runtime_seconds"] = round(perf_counter() - start, 1)
        reports.append(report)
        table = pd.concat(reports, ignore_index=True)
        base = table[table.model.eq("raw_pctr")].set_index("day").ndcg10
        table["delta_vs_raw"] = table.ndcg10 - table.day.map(base)
        table.to_csv(out / "metrics.csv", index=False)
        print(table.tail(4).to_string(index=False), flush=True)
    config = dict(parameters=PARAMS, groups={"raw_pctr": [], "rank_pctr": [], "rank_context": ["pctr_context"]},
                  validation_days=[2, 3, 4], gap_days=1,
                  versions=dict(lightgbm=lgb.__version__, pandas=pd.__version__, numpy=np.__version__))
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
