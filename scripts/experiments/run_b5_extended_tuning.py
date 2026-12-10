"""Tune B5 on day 3, shortlist with days 2 and 3, and confirm on day 4."""
import argparse
import json
import subprocess
import sys
from time import perf_counter

import numpy as np
import optuna
import pandas as pd

from scripts.validation import ndcg_per_search
from .run_b4_feature_ablations import write_configuration
from .run_b5_feature_ablations import B5, RANKER_PARAMS, fit_ranker_model
from .run_b5_tuning import select_features
from .run_catboost_tuning import summarize_candidate
from .run_e5_base_ablations import load_features
from .run_feature_ablations import DAYS, KEYS, ROOT, cache_directory, write_parquet
from .run_neural_feature_ablations import aligned_scores


STUDY = ROOT / "experiments/b5_extended_tuning"
MODULE = "scripts.experiments.run_b5_extended_tuning"
SCREEN_DAY = 3
SELECTION_DAYS = (2, 3)
CONFIRM_DAY = 4
SCREEN_TREES = (200, 300, 400)
LONG_TREES = (300, 400, 500, 650, 800, 1000)
TRIAL_COUNT = 32
SEED = 42
REPEAT_SEED = 2026
REFERENCE_ID = "baseline"
REFERENCE_TREES = 500
BASE_PROFILE = dict(
    depth=6, l2_leaf_reg=3.0, learning_rate=.05, beta=1.0, border_count=128,
    one_hot_max_size=10, sampling="bayesian_default", active_train_only=False,
)
SAMPLING = {
    "bayesian_default": dict(bootstrap_type="Bayesian", bagging_temperature=1.0),
    "bayesian_low": dict(bootstrap_type="Bayesian", bagging_temperature=.3),
    "bayesian_high": dict(bootstrap_type="Bayesian", bagging_temperature=2.0),
    "bernoulli_80": dict(bootstrap_type="Bernoulli", subsample=.8),
    "bernoulli_65": dict(bootstrap_type="Bernoulli", subsample=.65),
}
ANCHORS = (
    {"active_train_only": True},
    {"active_train_only": True, "beta": .65},
    {"active_train_only": True, "beta": 1.6},
    {"beta": .65},
    {"beta": 1.6},
    {"one_hot_max_size": 64},
    {"active_train_only": True, "one_hot_max_size": 64, "sampling": "bernoulli_80"},
    {"active_train_only": True, "sampling": "bayesian_low"},
    {"sampling": "bernoulli_80"},
    {"border_count": 254},
    {"depth": 5, "learning_rate": .08, "l2_leaf_reg": 6., "border_count": 64},
    {"depth": 7, "learning_rate": .055, "l2_leaf_reg": 12., "active_train_only": True},
    {"depth": 4, "learning_rate": .11, "l2_leaf_reg": 2., "active_train_only": True},
    {"depth": 8, "learning_rate": .06, "l2_leaf_reg": 18., "active_train_only": True},
    {"learning_rate": .03, "l2_leaf_reg": 10., "active_train_only": True},
    {"learning_rate": .1, "l2_leaf_reg": 8.},
)


def suggest(trial):
    return dict(
        depth=trial.suggest_int("depth", 4, 8),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", .5, 40., log=True),
        learning_rate=trial.suggest_float("learning_rate", .025, .14, log=True),
        beta=trial.suggest_float("beta", .5, 2., log=True),
        border_count=trial.suggest_categorical("border_count", [64, 128, 254]),
        one_hot_max_size=trial.suggest_categorical("one_hot_max_size", [10, 64]),
        sampling=trial.suggest_categorical("sampling", list(SAMPLING)),
        active_train_only=trial.suggest_categorical("active_train_only", [True, False]),
    )


def trial_path(identifier, day, seed, trees):
    return STUDY / "cache" / identifier / f"seed_{seed}" / f"day_{day}_{trees}.parquet"


def fit_worker(identifier, day, seed, checkpoints):
    start = perf_counter()
    config = json.loads((STUDY / "config.json").read_text(encoding="utf8"))
    profile_path = STUDY / "cache" / identifier / "params.json"
    profile = json.loads(profile_path.read_text(encoding="utf8"))
    selected = config["features"]
    train, valid, columns = load_features(selected["recipe"], selected["encoders"], day)
    if profile.pop("active_train_only"):
        active_queries = train.loc[train.target.gt(0), "search_id"].unique()
        train = train.loc[train.search_id.isin(active_queries)]
    beta = profile.pop("beta")
    sampling = SAMPLING[profile.pop("sampling")]
    objective = "QuerySoftMax" if beta == 1. else f"QuerySoftMax:beta={beta:.10g}"
    params = RANKER_PARAMS | profile | sampling | dict(
        iterations=max(checkpoints), loss_function=objective, random_seed=seed,
    )
    model, candidates = fit_ranker_model(train, valid, columns, params)
    predictions = valid[KEYS].reset_index(drop=True)
    for trees in checkpoints:
        predictions[f"score_{trees}"] = model.predict(
            candidates, ntree_end=trees, thread_count=RANKER_PARAMS["thread_count"],
        )
    if not np.isfinite(predictions.iloc[:, len(KEYS):].to_numpy()).all():
        raise ValueError(f"Non-finite predictions for {identifier}, day {day}, seed {seed}")
    path = trial_path(identifier, day, seed, max(checkpoints))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(predictions, path)
    print(f"{identifier} day={day} seed={seed} trees={max(checkpoints)} rows={len(train)} "
          f"seconds={perf_counter()-start:.1f}", flush=True)


def predictions(valid, identifier, profile, day, seed, checkpoints):
    path = trial_path(identifier, day, seed, max(checkpoints))
    profile_path = path.parent.parent / "params.json"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    write_configuration(profile_path, profile)
    if not path.is_file():
        args = [sys.executable, "-m", MODULE, "--worker", identifier, str(day), str(seed),
                *map(str, checkpoints)]
        for attempt in range(2):
            result = subprocess.run(args, cwd=ROOT)
            if result.returncode == 0 and path.is_file():
                break
            print(f"{identifier} day={day}: fit attempt {attempt+1} failed ({result.returncode})", flush=True)
        else:
            raise RuntimeError(f"Unable to fit {identifier}, day {day}, seed {seed}")
    return aligned_scores(valid, path)


def checkpoint_metrics(valid, identifier, profile, day, checkpoints):
    scores = predictions(valid, identifier, profile, day, SEED, checkpoints)
    return {trees: ndcg_per_search(valid, scores[f"score_{trees}"]) for trees in checkpoints}


def screen(valid):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Replay trials in the same order on resume. The worker reuses saved predictions.
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=16),
    )
    for override in ANCHORS:
        study.enqueue_trial(BASE_PROFILE | override)
    rows = []
    for _ in range(TRIAL_COUNT):
        trial = study.ask()
        identifier = f"trial_{trial.number:02d}"
        profile = suggest(trial)
        metrics = checkpoint_metrics(valid, identifier, profile, SCREEN_DAY, SCREEN_TREES)
        best = max(value.mean() for value in metrics.values())
        study.tell(trial, best)
        rows.extend(dict(candidate=identifier, trees=trees, ndcg10=result.mean(), **profile)
                    for trees, result in metrics.items())
        pd.DataFrame(rows).to_csv(STUDY / "screening.csv", index=False)
        print(f"Screened {identifier}: {best:.8f}", flush=True)
    return (pd.DataFrame(rows).sort_values(["ndcg10", "trees"], ascending=[False, True])
            .drop_duplicates("candidate"))


def select_finalists(screened, validation, references):
    # Keep both training populations and a slower learning rate through to the longer fit.
    selected = pd.concat([
        screened.head(6),
        screened.loc[~screened.active_train_only].head(1),
        screened.loc[screened.active_train_only].head(1),
        screened.loc[screened.learning_rate.le(.04)].head(1),
    ]).drop_duplicates("candidate")
    rows = []
    for trial in selected.to_dict("records"):
        identifier = trial["candidate"]
        profile = {key: trial[key] for key in BASE_PROFILE}
        daily = {day: checkpoint_metrics(validation[day], identifier, profile, day, LONG_TREES)
                 for day in SELECTION_DAYS}
        for trees in LONG_TREES:
            by_day = {f"day_{day}": daily[day][trees].mean() for day in SELECTION_DAYS}
            pooled = pd.concat([daily[day][trees] for day in SELECTION_DAYS]).mean()
            delta = pooled - pd.concat([references[day] for day in SELECTION_DAYS]).mean()
            rows.append(dict(candidate=identifier, trees=trees, ndcg10=pooled, delta=delta, **by_day, **profile))
        pd.DataFrame(rows).to_csv(STUDY / "selection.csv", index=False)
        print(f"Two-fold best {identifier}: {max(row['ndcg10'] for row in rows if row['candidate'] == identifier):.8f}",
              flush=True)
    ranked = (pd.DataFrame(rows).sort_values(["ndcg10", "trees"], ascending=[False, True])
              .drop_duplicates("candidate"))
    finalists = ranked.head(4).to_dict("records")
    write_configuration(STUDY / "finalists.json", finalists)
    return finalists


def save_oof(valid, score, identifier, day, seed):
    path = STUDY / "oof" / identifier / f"seed_{seed}" / f"day_{day}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(valid[KEYS].assign(score=score).reset_index(drop=True), path)


def evaluate_finalist(candidate, validation, seed):
    identifier, trees = candidate["candidate"], candidate["trees"]
    profile = {key: candidate[key] for key in BASE_PROFILE}
    metrics = {}
    for day, valid in validation.items():
        checkpoints = LONG_TREES if seed == SEED and day in SELECTION_DAYS else (trees,)
        score = predictions(valid, identifier, profile, day, seed, checkpoints)[f"score_{trees}"]
        save_oof(valid, score, identifier, day, seed)
        metrics[day] = ndcg_per_search(valid, score)
    return metrics


def repeat_baseline(validation):
    metrics = {}
    for day, valid in validation.items():
        score = predictions(valid, REFERENCE_ID, BASE_PROFILE, day, REPEAT_SEED,
                            (REFERENCE_TREES,))[f"score_{REFERENCE_TREES}"]
        save_oof(valid, score, REFERENCE_ID, day, REPEAT_SEED)
        metrics[day] = ndcg_per_search(valid, score)
    return metrics


def compare(metrics, baseline, query_days, contacts, identifier, seed):
    rows = summarize_candidate(metrics, baseline, query_days, contacts, B5, identifier, seed)
    return [{key: value.item() if isinstance(value, np.generic) else value
             for key, value in row.items()} for row in rows]


def run():
    STUDY.mkdir(parents=True, exist_ok=True)
    features = select_features()
    cache = cache_directory()
    config = dict(model=B5, features=features, cache=cache.name, base_params=RANKER_PARAMS,
                  baseline_profile=BASE_PROFILE, sampling=SAMPLING, anchors=ANCHORS, trials=TRIAL_COUNT,
                  screen_day=SCREEN_DAY, selection_days=SELECTION_DAYS, confirm_day=CONFIRM_DAY,
                  screen_trees=SCREEN_TREES, long_trees=LONG_TREES, seeds=[SEED, REPEAT_SEED])
    write_configuration(STUDY / "config.json", config)
    validation = {day: pd.read_parquet(cache / f"day_{day}/validation.parquet", columns=[*KEYS, "target"])
                  for day in DAYS}
    references = {}
    for day, valid in validation.items():
        score = aligned_scores(valid, ROOT / features["reference"] / f"oof_day_{day}.parquet").score
        references[day] = ndcg_per_search(valid, score)
    base = pd.concat(references.values())
    if len(base) != 18293 or not np.isclose(base.mean(), features["ndcg10"], atol=1e-10, rtol=0):
        raise ValueError("The B5 reference does not reproduce")
    query_days = pd.concat([valid.groupby("search_id").day.first() for valid in validation.values()])
    contacts = pd.concat([valid.groupby("search_id").target.max().eq(3) for valid in validation.values()])
    screened = screen(validation[SCREEN_DAY])
    finalists = select_finalists(screened, validation, references)
    rows, first_seed, first_metrics = [], {}, {}
    for candidate in finalists:
        metrics = evaluate_finalist(candidate, validation, SEED)
        result = compare(metrics, references, query_days, contacts, candidate["candidate"], SEED)
        rows.extend(result)
        first_seed[candidate["candidate"]] = result[-1]
        first_metrics[candidate["candidate"]] = metrics
        pd.DataFrame(rows).to_csv(STUDY / "confirmation.csv", index=False)
        print(result[-1], flush=True)

    # Lock the repeat candidates before seeing results for the second seed.
    # Prefer candidates that passed the first-seed promotion check.
    ordered = sorted(finalists, key=lambda candidate: (
        first_seed[candidate["candidate"]]["promoted"], first_seed[candidate["candidate"]]["delta"],
    ), reverse=True)
    to_repeat = ordered[:2]
    write_configuration(STUDY / "repeat_finalists.json", to_repeat)
    second_baseline = repeat_baseline(validation)
    mean_baseline = {day: (references[day] + second_baseline[day]) / 2 for day in DAYS}
    decisions = []
    for candidate in to_repeat:
        identifier = candidate["candidate"]
        metrics = evaluate_finalist(candidate, validation, REPEAT_SEED)
        result = compare(metrics, second_baseline, query_days, contacts, identifier, REPEAT_SEED)
        rows.extend(result)
        pd.DataFrame(rows).to_csv(STUDY / "confirmation.csv", index=False)
        first_held_out = next(row for row in rows if row["candidate"] == identifier
                              and row["seed"] == SEED and row["day"] == str(CONFIRM_DAY))
        held_out = next(row for row in result if row["day"] == str(CONFIRM_DAY))
        mean_metrics = {day: (first_metrics[identifier][day] + metrics[day]) / 2 for day in DAYS}
        mean_result = compare(mean_metrics, mean_baseline, query_days, contacts, identifier, "mean")[-1]
        decisions.append(dict(candidate=identifier, first_seed=first_seed[identifier], second_seed=result[-1],
                              mean_across_seeds=mean_result,
                              first_day4_delta=first_held_out["delta"], second_day4_delta=held_out["delta"],
                              promoted=bool(first_seed[identifier]["promoted"] and result[-1]["delta"] > 0
                                            and first_held_out["delta"] > 0 and held_out["delta"] > 0)))
        print(result[-1], flush=True)
    promoted = [row for row in decisions if row["promoted"]]
    recommendation = dict(selection=REFERENCE_ID, features=features, repeat=decisions,
                          baseline={str(SEED): base.mean(),
                                    str(REPEAT_SEED): pd.concat(second_baseline.values()).mean()})
    if promoted:
        winner = max(promoted, key=lambda row: row["first_seed"]["delta"] + row["second_seed"]["delta"])
        identifier = winner["candidate"]
        recommendation.update(selection=identifier, tuned=next(row for row in finalists
                                                               if row["candidate"] == identifier))
    write_configuration(STUDY / "recommendations.json", recommendation)
    print(json.dumps(recommendation, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        identifier, day, seed, *checkpoints = args.worker
        fit_worker(identifier, int(day), int(seed), tuple(map(int, checkpoints)))
    else:
        run()
