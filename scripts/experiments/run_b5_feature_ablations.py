"""Evaluate a fixed CatBoost QuerySoftMax ranker across the existing feature groups."""
import argparse
import json
import subprocess
import sys
from time import perf_counter

import catboost as cb
import numpy as np
import pandas as pd

from .prepare_neural_features import neural_cache
from .run_b4_feature_ablations import recipe_columns, save_fold, write_configuration
from .run_feature_ablations import CAT_COLUMNS, CAT_PARAMS, DAYS, KEYS, RECIPES, ROOT, cache_directory
from .run_neural_feature_ablations import detach_feature


B5 = "b5_catboost_querysoftmax"
STUDY = ROOT / "experiments/b5_feature_ablations"
MODULE = "scripts.experiments.run_b5_feature_ablations"
RANKER_PARAMS = dict(CAT_PARAMS, loss_function="QuerySoftMax", task_type="GPU", use_best_model=False)
ENCODER_VARIANTS = [("e5",), ("minilm",), ("minilm", "e5")]


def variant_name(recipe, encoders):
    return f"{recipe}_plus_{'_'.join(encoders)}" if encoders else recipe


def fit_ranker_model(train, valid, columns, params):
    categorical = [name for name in CAT_COLUMNS if name in columns]
    ordered = train.sort_values(["search_id", "item_id"])
    x, v = ordered[columns].copy(), valid[columns].copy()
    for name in categorical:
        x[name] = x[name].fillna(-1).astype("int64")
        v[name] = v[name].fillna(-1).astype("int64")
    groups = pd.factorize(ordered.search_id, sort=False)[0]
    training = cb.Pool(x, ordered.target, group_id=groups, cat_features=categorical)
    candidates = cb.Pool(v, cat_features=categorical)
    return cb.CatBoostRanker(**params).fit(training), candidates


def fit_ranker(train, valid, columns):
    model, candidates = fit_ranker_model(train, valid, columns, RANKER_PARAMS)
    return {"score": model.predict(candidates, thread_count=CAT_PARAMS["thread_count"])}


def fit_fold(recipe, day, encoders):
    cache = cache_directory()
    groups = json.loads((cache / "columns.json").read_text(encoding="utf8"))
    columns = recipe_columns(recipe, groups)
    fold = cache / f"day_{day}"
    train, valid = [pd.read_parquet(fold / f"{part}.parquet", columns=[*KEYS, "target", *columns])
                    for part in ("train", "validation")]
    for encoder in encoders:
        neural = pd.read_parquet(neural_cache() / f"{encoder}.parquet")
        train = detach_feature(train, neural, encoder)
        valid = detach_feature(valid, neural, encoder)
    columns.extend(encoders)
    variant = variant_name(recipe, encoders)
    start = perf_counter()
    scores = fit_ranker(train, valid, columns)
    save_fold(STUDY / B5 / variant, valid, scores,
              dict(model=B5, recipe=variant, tabular_recipe=recipe, encoders=list(encoders), day=day,
                   runtime_seconds=round(perf_counter()-start, 1)))


def ensure_fold(recipe, day, encoders=()):
    name = variant_name(recipe, encoders)
    directory = STUDY / B5 / name
    metric = directory / f"metrics_day_{day}.json"
    oof = directory / f"oof_day_{day}.parquet"
    if metric.is_file() and oof.is_file():
        return
    command = [sys.executable, "-m", MODULE, "--worker", recipe, str(day), *encoders]
    for attempt in range(2):
        proc = subprocess.run(command, cwd=ROOT)
        if proc.returncode == 0 and metric.is_file() and oof.is_file():
            return
        print(f"Worker failed for {name}, day {day}, attempt {attempt+1} ({proc.returncode})", flush=True)
    raise RuntimeError(f"Unable to complete {name} on day {day}")


def summarize():
    records = [json.loads(path.read_text(encoding="utf8"))
               for path in (STUDY / B5).glob("*/metrics_day_*.json")]
    daily = pd.DataFrame(records).sort_values(["recipe", "day"])
    daily.to_csv(STUDY / "metrics_by_day.csv", index=False)
    rows = []
    for recipe, part in daily.groupby("recipe"):
        if tuple(part.day) != DAYS:
            continue
        rows.append(dict(model=B5, recipe=recipe, folds=len(part),
                         active_searches=int(part.active_searches.sum()),
                         oof_ndcg10=np.average(part.ndcg10, weights=part.active_searches),
                         runtime_seconds=part.runtime_seconds.sum(),
                         **{f"day_{row.day}_ndcg10": row.ndcg10 for row in part.itertuples()}))
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary = summary.sort_values(["oof_ndcg10", "recipe"], ascending=[False, True])
    summary.to_csv(STUDY / "metrics_summary.csv", index=False)
    return summary


def run():
    STUDY.mkdir(parents=True, exist_ok=True)
    write_configuration(STUDY / "config.json", dict(
        model=B5, params=RANKER_PARAMS, catboost_version=cb.__version__, days=DAYS, gap_days=1,
        cache=cache_directory().name, neural_cache=neural_cache().name, recipes=RECIPES,
        encoder_variants=ENCODER_VARIANTS,
    ))
    for day in DAYS:
        for recipe in RECIPES:
            ensure_fold(recipe, day)
        summarize()
    tabular = summarize().loc[lambda data: data.recipe.isin(RECIPES)]
    if len(tabular) != len(RECIPES):
        raise ValueError("Complete the tabular recipes before adding encoder scores")
    best = tabular.iloc[0].recipe
    # Include the B2/B3 tabular recipe as a comparison even when the best ranker is simpler.
    parents = tuple(dict.fromkeys((best, "all_groups_tfidf")))
    print(f"Best tabular bundle: {best}. Encoder comparison: {parents}", flush=True)
    for recipe in parents:
        for day in DAYS:
            for encoders in ENCODER_VARIANTS:
                ensure_fold(recipe, day, encoders)
        summarize()
    print(summarize().to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs="+", metavar="ARG")
    args = parser.parse_args()
    if args.worker:
        recipe, day, *encoders = args.worker
        fit_fold(recipe, int(day), encoders)
    else:
        run()
