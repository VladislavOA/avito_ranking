"""Measure the incremental value of E5 on top of B2 + MiniLM."""
import argparse
import json
from time import perf_counter

import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_neural_features import STUDY as NEURAL_STUDY, neural_cache
from .report_feature_ablations import paired_interval
from .run_b4_feature_ablations import recipe_columns, save_fold, write_configuration
from .run_feature_ablations import CAT_PARAMS, DAYS, KEYS, ROOT, cache_directory, classifier_scores
from .run_neural_feature_ablations import aligned_scores, detach_feature


MODEL = "b2_multiclass"
STUDY = ROOT / "experiments" / "b2_combined_encoders"


def run(days):
    source = NEURAL_STUDY / MODEL
    config = json.loads((source / "config.json").read_text(encoding="utf8"))
    base = config["baseline_recipe"]
    reference = source / f"{base}_plus_minilm"
    variant = f"{base}_plus_minilm_e5"
    destination = STUDY / MODEL / variant
    destination.mkdir(parents=True, exist_ok=True)
    cache = cache_directory()
    encoders = neural_cache()
    if (config["original"]["params"] != CAT_PARAMS or config["neural_cache"] != encoders.name
            or config["original"]["cache"] != cache.name):
        raise ValueError("Baseline model parameters or feature cache changed")
    write_configuration(STUDY / "config.json", dict(
        model=MODEL, recipe=variant, reference=str(reference.relative_to(ROOT)),
        days=DAYS, encoder_features=["minilm", "e5"], original=config,
    ))
    groups = json.loads((cache / "columns.json").read_text(encoding="utf8"))
    columns = recipe_columns(base, groups)
    neural = {name: pd.read_parquet(encoders / f"{name}.parquet") for name in ("minilm", "e5")}
    read_columns = [*KEYS, "target", *columns]
    results, differences, query_days = [], [], []
    for day in days:
        fold = cache / f"day_{day}"
        output = destination / f"oof_day_{day}.parquet"
        control_path = reference / f"oof_day_{day}.parquet"
        valid = pd.read_parquet(fold / "validation.parquet", columns=read_columns)
        control = ndcg_per_search(valid, aligned_scores(valid, control_path).score)
        if not (destination / f"metrics_day_{day}.json").exists():
            train = pd.read_parquet(fold / "train.parquet", columns=read_columns)
            for name, data in neural.items():
                train = detach_feature(train, data, name)
                valid = detach_feature(valid, data, name)
            start = perf_counter()
            scores = classifier_scores(MODEL, train, valid, [*columns, *neural], config["original"]["device"])
            save_fold(destination, valid, scores, dict(model=MODEL, recipe=variant, day=day,
                                                       runtime_seconds=round(perf_counter()-start, 1)))
        ndcg = ndcg_per_search(valid, aligned_scores(valid, output).score)
        delta = ndcg - control
        differences.append(delta)
        query_days.append(valid.groupby("search_id").day.first())
        results.append(dict(day=day, active_searches=len(delta), minilm_ndcg10=control.mean(),
                            combined_ndcg10=ndcg.mean(), delta=delta.mean()))
        print(f"Day {day}: {control.mean():.6f} -> {ndcg.mean():.6f} ({delta.mean():+.6f})", flush=True)
    if tuple(days) == DAYS:
        delta = pd.concat(differences)
        low, high = paired_interval(delta, pd.concat(query_days))
        reference_mean = sum(row["minilm_ndcg10"] * row["active_searches"] for row in results) / len(delta)
        results.append(dict(day="all", active_searches=len(delta), minilm_ndcg10=reference_mean,
                            combined_ndcg10=reference_mean+delta.mean(), delta=delta.mean(),
                            ci95_low=low, ci95_high=high))
        report = pd.DataFrame(results)
        report.to_csv(STUDY / "metrics.csv", index=False)
        print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", type=int, choices=DAYS, default=DAYS)
    args = parser.parse_args()
    run(sorted(set(args.days)))
