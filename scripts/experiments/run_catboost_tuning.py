"""Screen CatBoost configurations on day 3 and confirm them on all temporal folds."""
import argparse
import json
import subprocess
import sys
from itertools import product
from time import monotonic, perf_counter

import catboost as cb
import numpy as np
import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_neural_features import STUDY as NEURAL_STUDY, neural_cache
from .report_feature_ablations import paired_interval
from .run_b4_feature_ablations import recipe_columns
from .run_feature_ablations import CAT_COLUMNS, CAT_PARAMS, DAYS, KEYS, ROOT, cache_directory, write_parquet
from .run_neural_feature_ablations import aligned_scores, detach_feature


STUDY = ROOT / "experiments/catboost_tuning"
MODULE = "scripts.experiments.run_catboost_tuning"
MODELS = {"b2": ("b2_multiclass", "minilm"), "b3": ("b3_two_binary", "e5")}
HEADS = {"multiclass": "b2", "action": "b3", "contact": "b3"}
CHECKPOINTS = (300, 500, 800)
GRID = {
    "multiclass": list(product((6, 5, 7), (3, 10), (.05,))) + [(6, 3, .03), (6, 3, .075)],
    "action": list(product((6, 5, 7), (3, 10), (.05,))),
    "contact": list(product((6, 5, 4), (3, 10), (.05,))),
}
REFERENCE = (6, 3, .05, 500)


def config_for(model):
    name, encoder = MODELS[model]
    directory = NEURAL_STUDY / name
    config = json.loads((directory / "config.json").read_text(encoding="utf8"))
    if (config["original"]["params"] != CAT_PARAMS or config["original"]["device"] != "GPU"
            or config["original"]["cache"] != cache_directory().name or config["neural_cache"] != neural_cache().name):
        raise ValueError(f"The controls for {model} require the original parameters and feature caches")
    return config, directory / f"{config['baseline_recipe']}_plus_{encoder}", encoder


def trial_path(head, day, profile, seed, trees):
    depth, l2, rate = profile
    return STUDY / "trials" / head / f"seed_{seed}" / f"d{depth}_l2_{l2}_lr_{rate:g}_trees_{trees}" / f"day_{day}.parquet"


def fit_trial(head, day, profile, seed, trees):
    start = perf_counter()
    config, _, encoder = config_for(HEADS[head])
    folds = cache_directory()
    groups = json.loads((folds / "columns.json").read_text(encoding="utf8"))
    columns = recipe_columns(config["baseline_recipe"], groups) + [encoder]
    neural = pd.read_parquet(neural_cache() / f"{encoder}.parquet")
    read_columns = [*KEYS, "target", *columns[:-1]]
    train, valid = [
        detach_feature(pd.read_parquet(folds / f"day_{day}/{part}.parquet", columns=read_columns), neural, encoder)
        for part in ("train", "validation")
    ]
    del neural
    for frame in (train, valid):
        for name in CAT_COLUMNS:
            frame[name] = frame[name].fillna(-1).astype("int64")
    target = train.target
    if head == "action":
        target = target.gt(0).astype("int8")
    elif head == "contact":
        target = target.eq(3).astype("int8")
    training = cb.Pool(train[columns], target, cat_features=list(CAT_COLUMNS))
    validation = cb.Pool(valid[columns], cat_features=list(CAT_COLUMNS))
    depth, l2, rate = profile
    params = dict(CAT_PARAMS, iterations=trees, depth=depth, l2_leaf_reg=l2, learning_rate=rate,
                  random_seed=seed, task_type="GPU", use_best_model=False,
                  loss_function="MultiClass" if head == "multiclass" else "Logloss")
    model = cb.CatBoostClassifier(**params).fit(training)
    row_scores = valid[KEYS].reset_index(drop=True)
    for checkpoint in CHECKPOINTS:
        if checkpoint <= trees:
            probabilities = model.predict_proba(validation, ntree_end=checkpoint, thread_count=6)
            score = probabilities @ model.classes_.astype(float) if head == "multiclass" else probabilities[:, 1]
            if not np.isfinite(score).all():
                raise ValueError("Non-finite model scores")
            row_scores[f"score_{checkpoint}"] = score
    path = trial_path(head, day, profile, seed, trees)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(row_scores, path)
    print(f"{head} day={day} params={profile} seed={seed}: {perf_counter()-start:.1f}s", flush=True)


def ensure_trial(head, day, profile, deadline, seed=42, trees=800):
    path = trial_path(head, day, profile, seed, trees)
    if path.is_file():
        return True
    for attempt in range(2):
        remaining = deadline - monotonic()
        if remaining < 15:
            return False
        command = [sys.executable, "-m", MODULE, "--worker", head, str(day), *map(str, profile),
                   str(seed), str(trees)]
        try:
            result = subprocess.run(command, cwd=ROOT, timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"Time limit reached during {head} day={day} params={profile}", flush=True)
            return False
        if result.returncode == 0 and path.is_file():
            return True
        print(f"Trial failed ({result.returncode}); head={head} day={day} params={profile} attempt={attempt+1}",
              flush=True)
    return False


def scores_for(valid, head, params, day, seed=42, trees=800):
    path = trial_path(head, day, tuple(params[:3]), seed, trees)
    return aligned_scores(valid, path)[f"score_{params[3]}"]


def evaluate(valid, scores):
    return ndcg_per_search(valid, scores)


def option_key(entry):
    return -entry[0], entry[1][3], entry[1][0], entry[1]


def screen(valid, controls, started, deadline):
    shortlist = STUDY / "shortlist.json"
    if shortlist.is_file():
        return json.loads(shortlist.read_text(encoding="utf8"))
    all_results = []
    best = {}
    for head, profiles in GRID.items():
        head_deadline = min(deadline, started+25*60) if head == "multiclass" else deadline
        top = []
        for profile in profiles:
            if not ensure_trial(head, 3, profile, head_deadline):
                continue
            frame = aligned_scores(valid, trial_path(head, 3, profile, 42, 800))
            choices = []
            for checkpoint in CHECKPOINTS:
                prob = frame[f"score_{checkpoint}"]
                if head == "action":
                    score = prob + 2*controls["b3"][3].score_contact
                elif head == "contact":
                    score = controls["b3"][3].score_action + 2*prob
                else:
                    score = prob
                ndcg = evaluate(valid, score).mean()
                params = (*profile, checkpoint)
                choices.append((ndcg, params, prob))
                all_results.append(dict(head=head, depth=profile[0], l2=profile[1], learning_rate=profile[2],
                                        trees=checkpoint, ndcg10=ndcg))
            top.append(min(choices, key=option_key))
            top = sorted(top, key=option_key)[:2]
            print(f"Screened {head} {profile}: {min(choices, key=option_key)[0]:.6f}", flush=True)
        best[head] = top
    pd.DataFrame(all_results).to_csv(STUDY / "screening_trials.csv", index=False)
    b2 = [dict(multiclass=list(params), day3_ndcg10=mean) for mean, params, _ in best["multiclass"]]
    combinations = []
    for action_i, (_, action, action_score) in enumerate(best["action"]):
        for contact_i, (_, contact, contact_score) in enumerate(best["contact"]):
            for weight in ((0, 1, 2, 3) if contact_i == 0 else (1, 2, 3)):
                ndcg = evaluate(valid, action_score + weight*contact_score).mean()
                combinations.append(dict(action=list(action), contact=list(contact), weight=weight, day3_ndcg10=ndcg))
    combinations.sort(key=lambda row: (-row["day3_ndcg10"], row["action"][3]+row["contact"][3],
                                       row["action"][0]+row["contact"][0], row["weight"]))
    pd.DataFrame(combinations).to_csv(STUDY / "screening_b3_pairs.csv", index=False)
    result = {"b2": b2, "b3": combinations[:2]}
    for model, candidates in result.items():
        for index, entry in enumerate(candidates, 1):
            entry["id"] = f"{model}_candidate_{index}"
    shortlist.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def candidate_score(valid, day, comb, deadline, seed=42, reference=False):
    heads = [head for head in HEADS if head in comb]
    trees = 500 if reference else 800
    probabilities = {}
    for head in heads:
        profile = tuple(comb[head][:3])
        if not ensure_trial(head, day, profile, deadline, seed, trees):
            return None
        probabilities[head] = scores_for(valid, head, comb[head], day, seed, trees)
    score = (probabilities["multiclass"] if "multiclass" in probabilities
             else probabilities["action"] + comb["weight"]*probabilities["contact"])
    path = STUDY / "oof" / comb["id"] / f"seed_{seed}" / f"day_{day}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = valid[KEYS].assign(score=score)
    if "contact" in probabilities:
        result = result.assign(score_action=probabilities["action"], score_contact=probabilities["contact"])
    if not path.exists():
        write_parquet(result.reset_index(drop=True), path)
    return evaluate(valid, score)


def summarize_candidate(results, references, query_days, contacts, model, identifier, seed):
    packets = []
    for day, ndcg in results.items():
        ref = references[day]
        delta = ndcg - ref
        lo, hi = paired_interval(delta, query_days)
        packets.append(dict(model=model, candidate=identifier, seed=seed, day=str(day), searches=len(ndcg),
                            ndcg10=ndcg.mean(), baseline_ndcg10=ref.mean(), delta=delta.mean(),
                            ci95_low=lo, ci95_high=hi, contact_delta=delta[contacts.reindex(delta.index)].mean()))
    if len(packets) == len(DAYS):
        ndcg = pd.concat(results.values())
        ref = pd.concat([references[day] for day in results])
        delta = ndcg - ref
        lo, hi = paired_interval(delta, query_days)
        positive_days = sum(row["delta"] > 0 for row in packets)
        packets.append(dict(model=model, candidate=identifier, seed=seed, day="all", searches=len(ndcg),
                            ndcg10=ndcg.mean(), baseline_ndcg10=ref.mean(), delta=delta.mean(), ci95_low=lo,
                            ci95_high=hi, contact_delta=delta[contacts.reindex(delta.index)].mean(),
                            positive_days=positive_days, promoted=lo > 0 and positive_days >= 2))
    return packets


def run(minutes):
    started = monotonic()
    deadline = started + 60*minutes
    STUDY.mkdir(parents=True, exist_ok=True)
    cache = cache_directory()
    validation = {day: pd.read_parquet(cache / f"day_{day}/validation.parquet", columns=[*KEYS, "target"])
                  for day in DAYS}
    controls, references = {}, {}
    for model in MODELS:
        _, path, _ = config_for(model)
        controls[model] = {day: aligned_scores(frame, path / f"oof_day_{day}.parquet")
                           for day, frame in validation.items()}
        references[model] = {day: evaluate(frame, controls[model][day].score) for day, frame in validation.items()}
    counts = dict(zip(DAYS, (5958, 5938, 6397)))
    expected = {"b2": .2936645553239897, "b3": .29316315742514437}
    for model, base in references.items():
        if any(len(base[day]) != counts[day] for day in DAYS) or not np.isclose(pd.concat(base.values()).mean(),
                                                                               expected[model], atol=1e-10):
            raise ValueError(f"The cached control did not reproduce for {model}")
    print("Verified B2 and B3 controls on all 18,293 queries", flush=True)
    query_days = pd.concat([frame.groupby("search_id").day.first() for frame in validation.values()])
    contacts = pd.concat([frame.groupby("search_id").target.max().eq(3) for frame in validation.values()])
    shortlist = screen(validation[3], controls, started, min(deadline-45*60, started+60*60))
    records, complete, promoted = [], [], []
    confirm_deadline = min(deadline-5*60, started+105*60)
    for place in range(2):
        for model in MODELS:
            if place >= len(shortlist[model]):
                continue
            candidate = shortlist[model][place]
            results = {}
            for day in DAYS:
                score = candidate_score(validation[day], day, candidate, confirm_deadline)
                if score is not None:
                    results[day] = score
            rows = summarize_candidate(results, references[model], query_days, contacts, model, candidate["id"], 42)
            records.extend(rows)
            pd.DataFrame(records).to_csv(STUDY / "confirmation.csv", index=False)
            if rows and rows[-1]["day"] == "all":
                entry = (rows[-1]["ndcg10"], model, candidate)
                complete.append(entry)
                if rows[-1]["promoted"]:
                    promoted.append(entry)
            if rows:
                print(rows[-1], flush=True)
    decisions = {model: {"selection": "baseline"} for model in MODELS}
    for _, model, candidate in sorted(promoted, key=lambda value: -value[0]):
        if decisions[model]["selection"] == "baseline":
            decisions[model] = {"selection": candidate["id"], "recipe": candidate}
    seed_candidates = promoted or complete
    if seed_candidates and deadline-monotonic() >= 5*60:
        _, model, candidate = max(seed_candidates, key=lambda value: value[0])
        base_recipe = (dict(multiclass=REFERENCE) if model == "b2"
                       else dict(action=REFERENCE, contact=REFERENCE, weight=2))
        base_recipe["id"] = f"{model}_baseline"
        new, ref = {}, {}
        for day in DAYS:
            left = candidate_score(validation[day], day, base_recipe, deadline-45, seed=2026, reference=True)
            right = candidate_score(validation[day], day, candidate, deadline-45, seed=2026)
            if left is not None and right is not None:
                ref[day], new[day] = left, right
        rows = summarize_candidate(new, ref, query_days, contacts, model, candidate["id"], 2026)
        records.extend(rows)
        pd.DataFrame(records).to_csv(STUDY / "confirmation.csv", index=False)
        if rows and rows[-1]["day"] == "all":
            decisions[model]["seed_2026_candidate"] = candidate["id"]
            decisions[model]["seed_2026_delta"] = rows[-1]["delta"]
            if rows[-1]["delta"] <= 0:
                decisions[model] = {"selection": "baseline", "seed_sensitive": candidate["id"],
                                    "seed_2026_delta": rows[-1]["delta"]}
    (STUDY / "recommendations.json").write_text(json.dumps(decisions, indent=2), encoding="utf8")
    print(json.dumps(decisions, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=120)
    parser.add_argument("--worker", nargs=7, metavar=("HEAD", "DAY", "DEPTH", "L2", "RATE", "SEED", "TREES"))
    args = parser.parse_args()
    if args.worker:
        head, day, depth, l2, rate, seed, trees = args.worker
        fit_trial(head, int(day), (int(depth), int(l2), float(rate)), int(seed), int(trees))
    else:
        if args.minutes < 60:
            parser.error("Use at least 60 minutes to reserve confirmation time")
        run(args.minutes)


if __name__ == "__main__":
    main()
