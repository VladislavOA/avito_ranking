"""Tune QuerySoftMax on day 3 and confirm the best checkpoints on days 2 and 4."""
import argparse
import json
import subprocess
import sys
from itertools import product
from time import monotonic, perf_counter

import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_e5_base import FEATURE, STUDY as E5_STUDY, cache_path
from .prepare_neural_features import neural_cache
from .run_b4_feature_ablations import write_configuration
from .run_b5_feature_ablations import B5, RANKER_PARAMS, STUDY as BASE_STUDY, fit_ranker_model
from .run_catboost_tuning import summarize_candidate
from .run_e5_base_ablations import CONTROL, destination, load_features
from .run_feature_ablations import DAYS, KEYS, ROOT, cache_directory, write_parquet
from .run_neural_feature_ablations import aligned_scores


STUDY = ROOT / "experiments/b5_tuning"
MODULE = "scripts.experiments.run_b5_tuning"
CHECKPOINTS = (300, 500, 800)
GRID = tuple(product((6, 5, 7), (3, 10), (.05,))) + ((6, 3, .03), (6, 3, .075))
REFERENCE = (6, 3, .05, 500)


def select_features():
    old = pd.read_csv(BASE_STUDY / "metrics_summary.csv")
    leader = old.sort_values("oof_ndcg10", ascending=False).iloc[0]
    path = BASE_STUDY / B5 / leader.recipe
    original = json.loads((path / "metrics_day_2.json").read_text(encoding="utf8"))
    selected = dict(recipe=original["tabular_recipe"], encoders=original["encoders"],
                    reference=str(path.relative_to(ROOT)), ndcg10=float(leader.oof_ndcg10))
    comparison = pd.read_csv(E5_STUDY / "metrics_summary.csv")
    extended = comparison.loc[comparison.model.eq(B5)].sort_values("ndcg10", ascending=False).iloc[0]
    if extended.ndcg10 > selected["ndcg10"]:
        recipe, encoders, _ = CONTROL[B5][extended.control_type]
        selected = dict(recipe=recipe, encoders=[*encoders, FEATURE],
                        reference=str(destination(B5, extended.control_type).relative_to(ROOT)),
                        ndcg10=float(extended.ndcg10))
    return selected


def trial_path(day, profile, seed, trees):
    depth, l2, rate = profile
    return STUDY / "trials" / f"seed_{seed}" / f"d{depth}_l2_{l2}_lr_{rate:g}_trees_{trees}" / f"day_{day}.parquet"


def worker(day, profile, seed, trees):
    start = perf_counter()
    config = json.loads((STUDY / "config.json").read_text(encoding="utf8"))
    chosen = config["features"]
    train, valid, columns = load_features(chosen["recipe"], chosen["encoders"], day)
    depth, l2, rate = profile
    params = dict(RANKER_PARAMS, iterations=trees, depth=depth, l2_leaf_reg=l2, learning_rate=rate, random_seed=seed)
    model, candidates = fit_ranker_model(train, valid, columns, params)
    prediction = valid[KEYS].reset_index(drop=True)
    for checkpoint in CHECKPOINTS:
        if checkpoint <= trees:
            prediction[f"score_{checkpoint}"] = model.predict(
                candidates, ntree_end=checkpoint, thread_count=RANKER_PARAMS["thread_count"],
            )
    path = trial_path(day, profile, seed, trees)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(prediction, path)
    runtime = path.with_suffix(".json")
    runtime.write_text(json.dumps({"runtime_seconds": round(perf_counter()-start, 1)}), encoding="utf8")
    print(f"B5 day={day} params={profile} seed={seed} trees={trees}: {perf_counter()-start:.1f}s", flush=True)


def ensure_trial(day, profile, deadline, seed=42, trees=800):
    output = trial_path(day, profile, seed, trees)
    if output.is_file():
        return output
    for attempt in range(2):
        remaining = deadline-monotonic()
        if remaining < 30:
            break
        args = [sys.executable, "-m", MODULE, "--worker", str(day), *map(str, profile), str(seed), str(trees)]
        try:
            status = subprocess.run(args, cwd=ROOT, timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"B5 trial reached the time limit on {day}, profile {profile}", flush=True)
            break
        if status.returncode == 0 and output.is_file():
            return output
        print(f"B5 trial failed on {day}, profile {profile}, attempt {attempt+1}, code {status.returncode}", flush=True)
    return None


def screen(valid, limit):
    path = STUDY / "shortlist.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf8"))
    results = []
    for profile in GRID:
        trial = ensure_trial(3, profile, limit)
        if trial is None:
            continue
        scores = aligned_scores(valid, trial)
        for checkpoint in CHECKPOINTS:
            ndcg = ndcg_per_search(valid, scores[f"score_{checkpoint}"]).mean()
            results.append(dict(depth=profile[0], l2=profile[1], learning_rate=profile[2],
                                trees=checkpoint, ndcg10=ndcg))
        pd.DataFrame(results).to_csv(STUDY / "screening_trials.csv", index=False)
    table = pd.DataFrame(results, columns=["depth", "l2", "learning_rate", "trees", "ndcg10"])
    ranked = table.sort_values(["ndcg10", "trees", "depth", "l2", "learning_rate"],
                               ascending=[False, True, True, True, True])
    finalists = ranked.drop_duplicates(["depth", "l2", "learning_rate"]).head(2).to_dict("records")
    for number, candidate in enumerate(finalists, 1):
        candidate["id"] = f"b5_candidate_{number}"
    path.write_text(json.dumps(finalists, indent=2), encoding="utf8")
    print(f"B5 finalists: {finalists}", flush=True)
    return finalists


def predict(valid, day, candidate, deadline, seed=42, training_trees=800):
    profile = (candidate["depth"], candidate["l2"], candidate["learning_rate"])
    trial = ensure_trial(day, profile, deadline, seed, training_trees)
    if trial is None:
        return None
    score = aligned_scores(valid, trial)[f"score_{candidate['trees']}"]
    path = STUDY / "oof" / candidate["id"] / f"seed_{seed}" / f"day_{day}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        write_parquet(valid[KEYS].assign(score=score).reset_index(drop=True), path)
    return ndcg_per_search(valid, score)


def run(minutes):
    started = monotonic()
    deadline = started + minutes*60
    STUDY.mkdir(parents=True, exist_ok=True)
    selected = select_features()
    cache = cache_directory()
    write_configuration(STUDY / "config.json", dict(
        model=B5, features=selected, params=RANKER_PARAMS,
        cache=cache.name, neural_cache=neural_cache().name, e5_base_cache=cache_path().parent.name,
        grid=GRID, checkpoints=CHECKPOINTS, days=DAYS,
    ))
    validation = {day: pd.read_parquet(cache / f"day_{day}/validation.parquet", columns=[*KEYS, "target"])
                  for day in DAYS}
    references = {day: ndcg_per_search(valid, aligned_scores(
        valid, ROOT / selected["reference"] / f"oof_day_{day}.parquet").score,
    ) for day, valid in validation.items()}
    baseline = pd.concat(references.values())
    if len(baseline) != 18293 or abs(baseline.mean()-selected["ndcg10"]) > 1e-10:
        raise ValueError("B5 control scores do not reproduce the selected feature result")
    print(f"B5 tuning control: {selected}", flush=True)
    query_days = pd.concat([f.groupby("search_id").day.first() for f in validation.values()])
    contacts = pd.concat([f.groupby("search_id").target.max().eq(3) for f in validation.values()])
    shortlist = screen(validation[3], min(started+50*60, deadline-25*60))
    rows, completed, promoted = [], [], []
    for candidate in shortlist:
        metrics = {}
        for day in DAYS:
            result = predict(validation[day], day, candidate, deadline-60)
            if result is not None:
                metrics[day] = result
        comparison = summarize_candidate(metrics, references, query_days, contacts, B5, candidate["id"], 42)
        rows.extend(comparison)
        if comparison and comparison[-1]["day"] == "all":
            completed.append((comparison[-1]["ndcg10"], candidate))
            if comparison[-1]["promoted"]:
                promoted.append(completed[-1])
            print(comparison[-1], flush=True)
        pd.DataFrame(rows).to_csv(STUDY / "confirmation.csv", index=False)
    decision = {"selection": "baseline", "features": selected}
    if promoted:
        _, winner = max(promoted, key=lambda row: row[0])
        decision.update(selection=winner["id"], tuned=winner)
    candidates = promoted or completed
    if candidates and deadline-monotonic() >= 25*60:
        _, challenger = max(candidates, key=lambda row: row[0])
        depth, l2, rate, iterations = REFERENCE
        base = dict(depth=depth, l2=l2, learning_rate=rate, trees=iterations, id="b5_baseline")
        control, measured = {}, {}
        for day in DAYS:
            first = predict(validation[day], day, base, deadline-60, seed=2026, training_trees=500)
            second = predict(validation[day], day, challenger, deadline-60, seed=2026)
            if first is not None and second is not None:
                control[day], measured[day] = first, second
        result = summarize_candidate(measured, control, query_days, contacts, B5, challenger["id"], 2026)
        rows.extend(result)
        pd.DataFrame(rows).to_csv(STUDY / "confirmation.csv", index=False)
        if result and result[-1]["day"] == "all":
            second_delta = result[-1]["delta"]
            decision.update(second_seed_candidate=challenger["id"], second_seed_delta=second_delta)
            if second_delta <= 0 and decision["selection"] == challenger["id"]:
                decision["selection"] = "baseline"
                decision["seed_sensitive"] = True
                decision.pop("tuned", None)
    (STUDY / "recommendations.json").write_text(json.dumps(decision, indent=2), encoding="utf8")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=90)
    parser.add_argument("--worker", nargs=6, metavar=("DAY", "DEPTH", "L2", "RATE", "SEED", "TREES"))
    args = parser.parse_args()
    if args.worker:
        day, depth, l2, rate, seed, trees = args.worker
        worker(int(day), (int(depth), int(l2), float(rate)), int(seed), int(trees))
    else:
        if args.minutes < 30:
            parser.error("Allow at least 30 minutes for screening and confirmation")
        run(args.minutes)
