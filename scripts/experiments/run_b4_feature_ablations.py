"""Evaluate XGBoost pairwise ranking with the same recipes and folds as B1–B3."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts.validation import ndcg_per_search
from .run_feature_ablations import (
    CAT_COLUMNS, DAYS, KEYS, RECIPES, ROOT, cache_directory, write_parquet,
)


B4 = "b4_xgboost_pairwise"
STUDY = ROOT / "experiments/b4_feature_ablations"
XGB_PARAMS = dict(objective="rank:pairwise", tree_method="hist", max_depth=6,
                  learning_rate=0.05, n_estimators=400, random_state=42, n_jobs=6,
                  lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=13,
                  enable_categorical=True, disable_default_eval_metric=True)


def recipe_columns(recipe, groups):
    columns = ["pctr", *(col for block in RECIPES[recipe] for col in groups[block])]
    if recipe == "without_user_history":
        columns = [col for col in columns if col not in ("user_known", "user_history_present", "user_views_7d")]
    return columns


def fit_b4(train, valid, columns, device):
    ordered = train.sort_values(["search_id", "item_id"])
    features, candidates = ordered[columns].copy(), valid[columns].copy()
    for column in CAT_COLUMNS:
        if column in columns:
            # Integer category names avoid using their numeric ordering.
            features[column] = features[column].fillna(-1).astype("int64").astype("category")
            values = candidates[column].fillna(-1).astype("int64").astype("category")
            candidates[column] = values.cat.set_categories(features[column].cat.categories)
    groups = ordered.groupby("search_id", sort=False).size().to_numpy()
    ranker = xgb.XGBRanker(**XGB_PARAMS, device="cuda" if device == "GPU" else "cpu")
    ranker.fit(features, ordered.target, group=groups)
    scores = ranker.get_booster().predict(xgb.DMatrix(candidates, enable_categorical=True, nthread=6))
    return {"score": scores}


def write_configuration(path, config):
    serialized = json.dumps(config, indent=2)
    if path.exists() and path.read_text(encoding="utf8") != serialized:
        raise ValueError(f"Saved configuration differs in {path}")
    path.write_text(serialized, encoding="utf8")


def save_fold(destination, valid, predictions, metadata):
    oof = valid[KEYS].assign(**predictions)
    ndcg = ndcg_per_search(valid, oof.score)
    record = dict(metadata, active_searches=len(ndcg), ndcg10=ndcg.mean())
    if "score_action" in predictions:
        record["ndcg10_action_only"] = ndcg_per_search(valid, oof.score_action).mean()
    destination.mkdir(parents=True, exist_ok=True)
    write_parquet(oof.reset_index(drop=True), destination / f"oof_day_{record['day']}.parquet")
    path = destination / f"metrics_day_{record['day']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf8")
    temporary.replace(path)
    print(f"{record['model']} {record['recipe']} day={record['day']}: {ndcg.mean():.6f}", flush=True)


def summarize_b4(require_complete=False):
    rows = [json.loads(path.read_text(encoding="utf8")) for path in (STUDY / B4).glob("*/metrics_day_*.json")]
    daily = pd.DataFrame(rows).sort_values(["recipe", "day"])
    results = []
    for recipe, fold_scores in daily.groupby("recipe"):
        weights = fold_scores.active_searches
        results.append(dict(model=B4, recipe=recipe, folds=len(fold_scores), active_searches=int(weights.sum()),
                            oof_ndcg10=np.average(fold_scores.ndcg10, weights=weights),
                            delta_vs_raw=np.average(fold_scores.ndcg10-fold_scores.raw_ndcg10, weights=weights),
                            **{f"day_{row.day}_ndcg10": row.ndcg10 for row in fold_scores.itertuples()}))
    summary = pd.DataFrame(results).sort_values("oof_ndcg10", ascending=False)
    if require_complete and (set(summary.recipe) != set(RECIPES) or not summary.folds.eq(len(DAYS)).all()):
        raise ValueError("Complete all B4 ablations before selecting the winning recipe")
    daily.to_csv(STUDY / "metrics_by_day.csv", index=False)
    summary.to_csv(STUDY / "metrics_summary.csv", index=False)
    return summary


def run(device, days):
    cache = cache_directory()
    columns = json.loads((cache / "columns.json").read_text(encoding="utf8"))
    model_directory = STUDY / B4
    model_directory.mkdir(parents=True, exist_ok=True)
    write_configuration(model_directory / "config.json",
                        dict(model=B4, params=XGB_PARAMS, device=device, version=xgb.__version__,
                             cache=cache.name, recipes=RECIPES, validation_days=DAYS, gap_days=1))
    for day in days:
        path = cache / f"day_{day}"
        train = pd.read_parquet(path / "train.parquet")
        valid = pd.read_parquet(path / "validation.parquet")
        raw = ndcg_per_search(valid, valid.pctr)
        for recipe in RECIPES:
            destination = model_directory / recipe
            if (destination / f"metrics_day_{day}.json").exists():
                continue
            start = perf_counter()
            predictions = fit_b4(train, valid, recipe_columns(recipe, columns), device)
            save_fold(destination, valid, predictions,
                      dict(model=B4, recipe=recipe, day=day, raw_ndcg10=raw.mean(),
                           runtime_seconds=round(perf_counter()-start, 1)))
    summarize_b4()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--days", type=int, choices=DAYS, nargs="+", default=DAYS)
    args = parser.parse_args()
    run(args.device, args.days)
