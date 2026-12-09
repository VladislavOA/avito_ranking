"""Prepare fold features and run fixed-parameter ablations for B1, B2 and B3."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.features import FEATURE_GROUPS, add_history, add_similarity, features
from scripts.validation import ndcg_per_search, temporal_folds
from .run_pctr_baselines import PARAMS, ROOT, top_ten


STUDY = ROOT / "experiments" / "feature_ablations"
SOURCE = ROOT / "data/processed/train.parquet"
KEYS = ["search_id", "item_id", "day"]
DAYS = (2, 3, 4)
CAT_COLUMNS = ("category", "location_id")
CAT_PARAMS = dict(iterations=500, depth=6, learning_rate=0.05, random_seed=42,
                  thread_count=6, verbose=False, allow_writing_files=False)
RECIPES = {
    "pctr": (),
    **{group: (group,) for group in FEATURE_GROUPS},
    "lexical_numbers": ("lexical", "numbers_models"),
    "all_groups": FEATURE_GROUPS,
    "without_user_history": tuple(group for group in FEATURE_GROUPS
                                  if group not in ("item_revisit", "category_preferences")),
    "all_groups_tfidf": (*FEATURE_GROUPS, "tfidf"),
    "all_groups_historical_rates": (*FEATURE_GROUPS, "historical_rates"),
}


def write_parquet(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, compression="zstd")
    temporary.replace(path)


def cache_directory():
    signature = hashlib.sha256(b"avito feature ablations v1")
    for path in (SOURCE, ROOT / "scripts/features.py", Path(__file__)):
        if path == SOURCE:
            signature.update(str(path.stat().st_size).encode())
            signature.update(str(path.stat().st_mtime_ns).encode())
        else:
            signature.update(path.read_bytes())
    return STUDY / "cache" / signature.hexdigest()[:16]


def prepare():
    cache = cache_directory()
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "columns.json"
    if manifest.exists():
        return
    data = pd.read_parquet(SOURCE)
    columns = {g: features(data.iloc[:1], g).columns.drop("pctr").tolist()
               for g in FEATURE_GROUPS}
    matrix = features(data, FEATURE_GROUPS)
    for day, training, validation in temporal_folds(data):
        path = cache / f"day_{day}"
        path.mkdir(exist_ok=True)
        train, valid = data.iloc[training], data.iloc[validation]
        if not (path / "validation.parquet").exists():
            train_x, valid_x = matrix.iloc[training].copy(), matrix.iloc[validation].copy()
            start = perf_counter()
            add_similarity(train, valid, train_x, valid_x)
            add_history(train, valid, train_x, valid_x)
            write_parquet(train[KEYS + ["target"]].join(train_x.astype("float32")), path / "train.parquet")
            write_parquet(valid[KEYS + ["target"]].join(valid_x.astype("float32")), path / "validation.parquet")
            print(f"Prepared day {day} in {perf_counter() - start:.0f}s", flush=True)
        all_columns = pd.read_parquet(path / "validation.parquet").columns
        columns["tfidf"] = ["tfidf", "tfidf_rank"]
        columns["historical_rates"] = [c for c in all_columns if c.startswith(("count_", "rate_"))]
    manifest.write_text(json.dumps(columns, indent=2), encoding="utf8")


def rank_scores(train, valid, columns):
    ordered = train.sort_values(["search_id", "item_id"])
    x, v = ordered[columns].copy(), valid[columns].copy()
    for col in CAT_COLUMNS:
        if col in columns:
            x[col] = x[col].astype("category")
            v[col] = pd.Categorical(v[col], categories=x[col].cat.categories)
    ranker = lgb.LGBMRanker(**PARAMS)
    ranker.fit(x, ordered.target.map({0: 0, 1: 1, 3: 2}),
               group=ordered.groupby("search_id", sort=False).size().to_numpy())
    return {"score": ranker.predict(v)}


def classifier_scores(model, train, valid, columns, device):
    x, v = train[columns].copy(), valid[columns].copy()
    categorical = [col for col in CAT_COLUMNS if col in columns]
    for col in categorical:
        x[col] = x[col].fillna(-1).astype("int64")
        v[col] = v[col].fillna(-1).astype("int64")
    candidates = cb.Pool(v, cat_features=categorical)

    def probabilities(target, objective):
        classifier = cb.CatBoostClassifier(**CAT_PARAMS, loss_function=objective, task_type=device)
        data = cb.Pool(x, target, cat_features=categorical)
        classifier.fit(data)
        return classifier.predict_proba(candidates), classifier.classes_

    if model == "b2_multiclass":
        values, classes = probabilities(train.target, "MultiClass")
        return {"score": values @ classes.astype(float)}
    action, _ = probabilities(train.target.gt(0).astype("int8"), "Logloss")
    contact, _ = probabilities(train.target.eq(3).astype("int8"), "Logloss")
    return {"score": action[:, 1] + 2*contact[:, 1],
            "score_action": action[:, 1], "score_contact": contact[:, 1]}


def run(model, device, days):
    cache = cache_directory()
    groups = json.loads((cache / "columns.json").read_text(encoding="utf8"))
    model_dir = STUDY / model
    model_dir.mkdir(parents=True, exist_ok=True)
    config_path = model_dir / "config.json"
    config = dict(model=model, params=PARAMS if model == "b1_lambdarank" else CAT_PARAMS,
                  device="CPU" if model == "b1_lambdarank" else device, cache=cache.name,
                  recipes=RECIPES, fold_days=DAYS, gap_days=1,
                  versions=dict(lightgbm=lgb.__version__, catboost=cb.__version__, pandas=pd.__version__))
    serialized = json.dumps(config, indent=2)
    if config_path.exists() and config_path.read_text(encoding="utf8") != serialized:
        raise ValueError(f"Configuration differs from existing run in {model_dir}")
    config_path.write_text(serialized, encoding="utf8")
    for day in days:
        path = cache / f"day_{day}"
        train = pd.read_parquet(path / "train.parquet")
        valid = pd.read_parquet(path / "validation.parquet")
        raw = ndcg_per_search(valid, valid.pctr)
        raw_order = top_ten(valid.assign(score=valid.pctr))
        for recipe, blocks in RECIPES.items():
            destination = model_dir / recipe
            destination.mkdir(exist_ok=True)
            metric_path = destination / f"metrics_day_{day}.json"
            if metric_path.exists():
                continue
            start = perf_counter()
            cols = ["pctr", *(col for block in blocks for col in groups[block])]
            if recipe == "without_user_history":
                cols = [col for col in cols if col not in ("user_known", "user_history_present", "user_views_7d")]
            if model == "b1_lambdarank":
                predictions = rank_scores(train, valid, cols)
            else:
                predictions = classifier_scores(model, train, valid, cols, device)
            oof = valid[KEYS].assign(**predictions)
            ndcg = ndcg_per_search(valid, oof.score)
            order = top_ten(oof)
            metrics = dict(model=model, recipe=recipe, day=day, active_searches=len(ndcg),
                           ndcg10=ndcg.mean(), delta_vs_raw=(ndcg - raw).mean(),
                           changed_top10_vs_raw=np.mean([items != raw_order[key] for key, items in order.items()]),
                           runtime_seconds=round(perf_counter()-start, 1))
            if "score_action" in oof:
                metrics["ndcg10_action_only"] = ndcg_per_search(valid, oof.score_action).mean()
            write_parquet(oof.reset_index(drop=True), destination / f"oof_day_{day}.parquet")
            temporary = metric_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(metrics, indent=2), encoding="utf8")
            temporary.replace(metric_path)
            print(f"{model} {recipe} day={day}: {ndcg.mean():.6f} ({metrics['runtime_seconds']:.1f}s)", flush=True)


def summarize():
    rows = [json.loads(path.read_text(encoding="utf8"))
            for path in STUDY.glob("b*/*/metrics_day_*.json")]
    metrics = pd.DataFrame(rows).sort_values(["model", "recipe", "day"])
    results = []
    for (model, recipe), group in metrics.groupby(["model", "recipe"]):
        weights = group.active_searches
        row = dict(model=model, recipe=recipe, folds=len(group), active_searches=weights.sum(),
                   oof_ndcg10=np.average(group.ndcg10, weights=weights),
                   oof_delta_vs_raw=np.average(group.delta_vs_raw, weights=weights),
                   positive_days=int(group.delta_vs_raw.gt(0).sum()),
                   runtime_seconds=group.runtime_seconds.sum())
        row.update({f"day_{r.day}_ndcg10": r.ndcg10 for r in group.itertuples()})
        if group.get("ndcg10_action_only", pd.Series(dtype=float)).notna().all() and model=="b3_two_binary":
            row["oof_ndcg10_action_only"] = np.average(group.ndcg10_action_only, weights=weights)
        results.append(row)
    summary = pd.DataFrame(results)
    baseline = summary.loc[summary.recipe.eq("pctr") & summary.folds.eq(len(DAYS))].set_index("model").oof_ndcg10
    summary["delta_vs_model_pctr"] = summary.oof_ndcg10 - summary.model.map(baseline)
    metrics.to_csv(STUDY / "metrics_by_day.csv", index=False)
    summary.sort_values(["model", "oof_ndcg10"], ascending=[True, False]).to_csv(STUDY / "metrics_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "b1_lambdarank", "b2_multiclass", "b3_two_binary", "summary"])
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--days", type=int, choices=DAYS, nargs="+", default=DAYS)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "summary":
        summarize()
    else:
        run(args.stage, args.device, args.days)


if __name__ == "__main__":
    main()
