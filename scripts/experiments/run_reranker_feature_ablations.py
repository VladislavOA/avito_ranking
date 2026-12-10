"""Compare BGE and cross-fitted MiniLM as CatBoost features in B2 and B5."""
import argparse
import json
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_reranker_features import CACHE, INNER_FOLDS, STUDY, TUNED, minilm_paths
from .report_b5_ensemble_value import BASELINES, compare_top10, positions
from .run_b4_feature_ablations import save_fold, write_configuration
from .run_b5_feature_ablations import B5, RANKER_PARAMS, fit_ranker
from .run_b5_tuning import select_features
from .run_catboost_tuning import summarize_candidate
from .run_e5_base_ablations import B2, load_features
from .run_feature_ablations import CAT_PARAMS, DAYS, KEYS, ROOT, cache_directory, classifier_scores
from .run_neural_feature_ablations import aligned_scores, detach_feature


MODELS = (B2, B5)
VARIANTS = {
    "replace_minilm_bge": ("bge", True),
    "add_bge": ("bge", False),
    "replace_minilm_tuned": (TUNED, True),
}
MODULE = "scripts.experiments.run_reranker_feature_ablations"
PREPARE = "scripts.experiments.prepare_reranker_features"
EXPECTED_NDCG10 = {B2: .2936645553239897, B5: .29724114542734437}


def configuration():
    controls = {
        B2: dict(recipe="all_groups_tfidf", encoders=["minilm"],
                 reference=str(BASELINES["b2_multiclass_minilm"].relative_to(ROOT))),
        B5: select_features(),
    }
    return dict(controls=controls, days=DAYS, gap_days=1, variants=VARIANTS, inner_folds=INNER_FOLDS,
                b2_params=CAT_PARAMS, b5_params=RANKER_PARAMS, cache=cache_directory().name)


def fit_fold(model, variant, day):
    destination = STUDY / model / variant
    if ((destination / f"metrics_day_{day}.json").is_file()
            and (destination / f"oof_day_{day}.parquet").is_file()):
        return
    control = configuration()["controls"][model]
    feature, replace = VARIANTS[variant]
    encoders = [name for name in control["encoders"] if not (replace and name == "minilm")]
    train, valid, columns = load_features(control["recipe"], encoders, day)
    if feature == TUNED:
        train_path, valid_path = minilm_paths(day)
        train_scores = pd.read_parquet(train_path)
        valid_scores = pd.read_parquet(valid_path)
    else:
        train_scores = valid_scores = pd.read_parquet(CACHE / "bge.parquet")
    train = detach_feature(train, train_scores, feature)
    valid = detach_feature(valid, valid_scores, feature)
    if replace:
        position = len(columns)-len(encoders)+control["encoders"].index("minilm")
        columns.insert(position, feature)
    else:
        columns.append(feature)
    start = perf_counter()
    predictions = (fit_ranker(train, valid, columns) if model == B5
                   else classifier_scores(model, train, valid, columns, "GPU"))
    save_fold(destination, valid, predictions, dict(model=model, recipe=variant, day=day,
              encoders=[name for name in columns if name in {*encoders, feature}],
              runtime_seconds=round(perf_counter()-start, 1)))
    print(f"{model} {variant} day={day} seconds={perf_counter()-start:.1f}", flush=True)


def run_stage(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    for attempt in range(2):
        proc = subprocess.run(command, cwd=ROOT)
        if proc.returncode == 0:
            return
        print(f"Failure in {module} {args} (attempt {attempt+1}, exit {proc.returncode})", flush=True)
    raise RuntimeError(f"Could not complete {module} {args}")


def report():
    config = configuration()
    valid = {day: pd.read_parquet(cache_directory() / f"day_{day}/validation.parquet", columns=[*KEYS, "target"])
             for day in DAYS}
    query_days = pd.concat([frame.groupby("search_id").day.first() for frame in valid.values()])
    contacts = pd.concat([frame.groupby("search_id").target.max().eq(3) for frame in valid.values()])
    rows, top10, head_to_head = [], [], []
    for model in MODELS:
        reference = ROOT / config["controls"][model]["reference"]
        base_scores = {day: aligned_scores(frame, reference / f"oof_day_{day}.parquet").score
                       for day, frame in valid.items()}
        base = {day: ndcg_per_search(frame, base_scores[day]) for day, frame in valid.items()}
        pooled = pd.concat(list(base.values()))
        if len(pooled) != 18293 or not np.isclose(pooled.mean(), EXPECTED_NDCG10[model], atol=1e-10, rtol=0):
            raise ValueError(f"Unexpected control score for {model}")
        rows.extend(summarize_candidate(base, base, query_days, contacts, model, "baseline", 42))
        base_pos = {day: positions(frame, base_scores[day]) for day, frame in valid.items()}
        by_variant = {}
        for variant in VARIANTS:
            results = {}
            for day, frame in valid.items():
                path = STUDY / model / variant / f"oof_day_{day}.parquet"
                if not path.is_file():
                    continue
                score = aligned_scores(frame, path).score
                results[day] = ndcg_per_search(frame, score)
                divergence = compare_top10(frame, base_pos[day], positions(frame, score), base[day]-results[day])
                top10.append(dict(model=model, variant=variant, day=day,
                                  top10_overlap=divergence["shared_slots"]/divergence["slots"], **divergence))
            rows.extend(summarize_candidate(results, base, query_days, contacts, model, variant, 42))
            by_variant[variant] = results
        add = by_variant["add_bge"]
        replace = by_variant["replace_minilm_bge"]
        if add.keys() == replace.keys() == set(DAYS):
            head_to_head.extend(summarize_candidate(
                add, replace, query_days, contacts, model, "add_bge_vs_replace_minilm_bge", 42,
            ))
    table = pd.DataFrame(rows)
    table.to_csv(STUDY / "metrics.csv", index=False)
    pd.DataFrame(top10).to_csv(STUDY / "top10_by_day.csv", index=False)
    if head_to_head:
        pd.DataFrame(head_to_head).to_csv(STUDY / "bge_head_to_head.csv", index=False)
    print(table.loc[table.day.eq("all"), ["model", "candidate", "ndcg10", "delta", "ci95_low",
                                         "ci95_high", "contact_delta"]].to_string(index=False), flush=True)
    return table


def run():
    write_configuration(STUDY / "config.json", configuration())
    run_stage(PREPARE, "bge")
    for variant in VARIANTS:
        for day in DAYS:
            if variant == "replace_minilm_tuned":
                run_stage(PREPARE, TUNED, "--day", day)
            for model in MODELS:
                run_stage(MODULE, "fit", model, variant, day)
        report()
    table = pd.read_csv(STUDY / "metrics.csv")
    if len(table.loc[table.day.eq("all")]) != len(MODELS)*(len(VARIANTS)+1):
        raise ValueError("Ablations are missing some evaluation folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run")
    commands.add_parser("report")
    fit = commands.add_parser("fit")
    fit.add_argument("model", choices=MODELS)
    fit.add_argument("variant", choices=VARIANTS)
    fit.add_argument("day", type=int, choices=DAYS)
    args = parser.parse_args()
    STUDY.mkdir(parents=True, exist_ok=True)
    if args.command == "fit":
        fit_fold(args.model, args.variant, args.day)
    elif args.command == "report":
        report()
    else:
        run()
