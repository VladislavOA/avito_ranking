"""Add E5-base to the strongest tabular and strongest overall B2–B5 recipes."""
import argparse
import json
import subprocess
import sys
from time import perf_counter

import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_e5_base import FEATURE, MODEL, REVISION, STUDY, cache_path
from .prepare_neural_features import STUDY as NEURAL_STUDY, neural_cache
from .report_feature_ablations import paired_interval
from .run_b4_feature_ablations import (
    B4, STUDY as B4_STUDY, XGB_PARAMS, fit_b4, recipe_columns, save_fold, write_configuration,
)
from .run_b5_feature_ablations import B5, RANKER_PARAMS, STUDY as B5_STUDY, fit_ranker, variant_name
from .run_feature_ablations import (
    CAT_PARAMS, DAYS, KEYS, ROOT, STUDY as TABULAR_STUDY, cache_directory, classifier_scores,
)
from .run_neural_feature_ablations import aligned_scores, detach_feature


B2 = "b2_multiclass"
B3 = "b3_two_binary"
MODULE = "scripts.experiments.run_e5_base_ablations"
CONTROL = {
    B2: {
        "tabular": ("all_groups_tfidf", (), TABULAR_STUDY),
        "overall": ("all_groups_tfidf", ("minilm", "e5"), ROOT / "experiments/b2_combined_encoders"),
    },
    B3: {
        "tabular": ("all_groups_tfidf", (), TABULAR_STUDY),
        "overall": ("all_groups_tfidf", ("e5",), NEURAL_STUDY),
    },
    B4: {
        "tabular": ("item_revisit", (), B4_STUDY),
        "overall": ("item_revisit", ("e5",), NEURAL_STUDY),
    },
    B5: {
        "tabular": ("all_groups_tfidf", (), B5_STUDY),
        "overall": ("all_groups_tfidf", ("minilm", "e5"), B5_STUDY),
    },
}


def destination(model, kind):
    recipe, encoders, _ = CONTROL[model][kind]
    return STUDY / model / variant_name(recipe, (*encoders, FEATURE))


def control_path(model, kind, day):
    recipe, encoders, folder = CONTROL[model][kind]
    return folder / model / variant_name(recipe, encoders) / f"oof_day_{day}.parquet"


def load_features(recipe, encoders, day):
    cache = cache_directory()
    columns = recipe_columns(recipe, json.loads((cache / "columns.json").read_text(encoding="utf8")))
    base_columns = [*KEYS, "target", *columns]
    fold = cache / f"day_{day}"
    train, valid = [pd.read_parquet(fold / f"{part}.parquet", columns=base_columns)
                    for part in ("train", "validation")]
    for feature in encoders:
        path = cache_path() if feature == FEATURE else neural_cache() / f"{feature}.parquet"
        values = pd.read_parquet(path)
        train = detach_feature(train, values, feature)
        valid = detach_feature(valid, values, feature)
    columns.extend(encoders)
    return train, valid, columns


def fit_fold(model, kind, day):
    recipe, encoders, _ = CONTROL[model][kind]
    train, valid, columns = load_features(recipe, (*encoders, FEATURE), day)
    start = perf_counter()
    if model == B4:
        scores = fit_b4(train, valid, columns, "GPU")
    elif model == B5:
        scores = fit_ranker(train, valid, columns)
    else:
        scores = classifier_scores(model, train, valid, columns, "GPU")
    output = destination(model, kind)
    save_fold(output, valid, scores, dict(model=model, recipe=output.name, control_type=kind, day=day,
                                         runtime_seconds=round(perf_counter()-start, 1)))


def ensure_fold(model, kind, day):
    output = destination(model, kind)
    metric = output / f"metrics_day_{day}.json"
    oof = output / f"oof_day_{day}.parquet"
    if metric.is_file() and oof.is_file():
        return
    for attempt in range(2):
        result = subprocess.run([sys.executable, "-m", MODULE, "--worker", model, kind, str(day)], cwd=ROOT)
        if result.returncode == 0 and metric.is_file() and oof.is_file():
            return
        print(f"Failed: {model} {kind} day {day}, attempt {attempt+1}, exit {result.returncode}", flush=True)
    raise RuntimeError(f"Could not complete {model} {kind} on day {day}")


def report():
    validation = {day: pd.read_parquet(cache_directory() / f"day_{day}/validation.parquet", columns=[*KEYS, "target"])
                  for day in DAYS}
    query_days = pd.concat([f.groupby("search_id").day.first() for f in validation.values()])
    daily, summary, encoder_comparison = [], [], []
    for model, controls in CONTROL.items():
        for kind, (recipe, encoders, _) in controls.items():
            actual, references = [], []
            small_encoder_deltas = []
            start = len(daily)
            for day, valid in validation.items():
                output = destination(model, kind) / f"oof_day_{day}.parquet"
                control = aligned_scores(valid, control_path(model, kind, day))
                scores = aligned_scores(valid, output)
                measured = ndcg_per_search(valid, scores.score)
                baseline = ndcg_per_search(valid, control.score)
                actual.append(measured)
                references.append(baseline)
                daily.append(dict(model=model, control_type=kind, day=day, searches=len(measured),
                                  control_ndcg10=baseline.mean(), ndcg10=measured.mean(),
                                  delta=(measured-baseline).mean()))
                if kind == "tabular":
                    small_study = B5_STUDY if model == B5 else NEURAL_STUDY
                    small_oof = small_study / model / variant_name(recipe, ("e5",)) / f"oof_day_{day}.parquet"
                    small_scores = aligned_scores(valid, small_oof)
                    small_encoder_deltas.append(measured - ndcg_per_search(valid, small_scores.score))
            measured, baseline = pd.concat(actual), pd.concat(references)
            delta = measured - baseline
            low, high = paired_interval(delta, query_days)
            summary.append(dict(model=model, control_type=kind, control_recipe=variant_name(recipe, encoders),
                                searches=len(delta), control_ndcg10=baseline.mean(), ndcg10=measured.mean(),
                                delta=delta.mean(), ci95_low=low, ci95_high=high,
                                positive_days=sum(row["delta"] > 0 for row in daily[start:])))
            if small_encoder_deltas:
                encoder_delta = pd.concat(small_encoder_deltas)
                low, high = paired_interval(encoder_delta, query_days)
                encoder_comparison.append(dict(model=model, tabular_recipe=recipe,
                                               base_ndcg10=measured.mean(),
                                               small_ndcg10=measured.mean()-encoder_delta.mean(),
                                               delta_base_minus_small=encoder_delta.mean(),
                                               ci95_low=low, ci95_high=high))
    pd.DataFrame(daily).to_csv(STUDY / "metrics_by_day.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(STUDY / "metrics_summary.csv", index=False)
    pd.DataFrame(encoder_comparison).to_csv(STUDY / "comparison_with_e5_small.csv", index=False)
    print(table.to_string(index=False), flush=True)


def run():
    STUDY.mkdir(parents=True, exist_ok=True)
    if not cache_path().is_file():
        raise ValueError("Prepare the E5-base features first")
    write_configuration(STUDY / "config.json", dict(
        encoder=MODEL, revision=REVISION, e5_base_cache=cache_path().parent.name, neural_cache=neural_cache().name,
        tabular_cache=cache_directory().name, folds=DAYS, device="GPU",
        params={"b2_b3": CAT_PARAMS, B4: XGB_PARAMS, B5: RANKER_PARAMS},
        controls={model: {kind: [recipe, encoders, str(folder.relative_to(ROOT))]
                          for kind, (recipe, encoders, folder) in variants.items()}
                  for model, variants in CONTROL.items()},
    ))
    # Check all reference files before fitting new trees.
    for model, controls in CONTROL.items():
        for kind in controls:
            for day in DAYS:
                path = control_path(model, kind, day)
                if not path.is_file():
                    raise FileNotFoundError(path)
    for model, controls in CONTROL.items():
        for day in DAYS:
            for kind in controls:
                ensure_fold(model, kind, day)
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, metavar=("MODEL", "CONTROL", "DAY"))
    args = parser.parse_args()
    if args.worker:
        model, kind, day = args.worker
        fit_fold(model, kind, int(day))
    else:
        run()
