"""Day-4 ablations of item exposure counts and smoothed action rates."""
import argparse
import json
from time import perf_counter

import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_neural_features import STUDY as NEURAL_STUDY, neural_cache
from .report_feature_ablations import paired_interval
from .run_b4_feature_ablations import recipe_columns, save_fold, write_configuration
from .run_feature_ablations import KEYS, ROOT, cache_directory, classifier_scores
from .run_neural_feature_ablations import aligned_scores, detach_feature


STUDY = ROOT / "experiments/item_history_ablations"
DAY = 4
BASELINES = {"b2_multiclass": "minilm", "b3_two_binary": "e5"}
VARIANTS = {
    "item_exposures": ["item_seen", "count_item_id"],
    "item_exposures_and_action_rate": ["item_seen", "count_item_id", "rate_item_id"],
}


def load_fold(columns, encoder):
    fold = cache_directory() / f"day_{DAY}"
    neural = pd.read_parquet(neural_cache() / f"{encoder}.parquet")
    frames = []
    for partition in ("train", "validation"):
        data = pd.read_parquet(fold / f"{partition}.parquet", columns=[
            *KEYS, "target", *columns, "count_item_id", "rate_item_id",
        ])
        data = detach_feature(data, neural, encoder)
        # Both count and rate use days at least two earlier than the scored row.
        data["item_seen"] = data.count_item_id.gt(0).astype("uint8")
        frames.append(data)
    return tuple(frames)


def evaluate(valid, scores_by_variant, model, encoder):
    query_day = valid.groupby("search_id").day.first()
    seen = valid.groupby("search_id").item_seen.max().astype(bool)
    ndcgs = {name: ndcg_per_search(valid, scores.score) for name, scores in scores_by_variant.items()}
    baseline = ndcgs["baseline"]
    seen = seen.reindex(baseline.index)
    comparisons = []
    for variant, result in ndcgs.items():
        reference = "item_exposures" if variant == "item_exposures_and_action_rate" else "baseline"
        for subset, subset_index in (
            ("all", baseline.index), ("seen_item", seen.index[seen]),
            ("only_unseen_items", seen.index[~seen]),
        ):
            score = result.loc[subset_index]
            delta = score - baseline.loc[subset_index]
            low, high = paired_interval(delta, query_day)
            incremental = score - ndcgs[reference].loc[subset_index]
            inc_low, inc_high = paired_interval(incremental, query_day)
            comparisons.append(dict(
                model=model, encoder=encoder, variant=variant, slice=subset, searches=len(score),
                ndcg10=score.mean(), delta_vs_baseline=delta.mean(), ci95_low=low, ci95_high=high,
                reference=reference, delta_vs_reference=incremental.mean(),
                reference_ci95_low=inc_low, reference_ci95_high=inc_high,
            ))
    return pd.DataFrame(comparisons)


def run(model):
    encoder = BASELINES[model]
    base_dir = NEURAL_STUDY / model
    config = json.loads((base_dir / "config.json").read_text(encoding="utf8"))
    recipe = config["baseline_recipe"]
    device = config["original"]["device"]
    base_predictions = base_dir / f"{recipe}_plus_{encoder}" / f"oof_day_{DAY}.parquet"
    groups = json.loads((cache_directory() / "columns.json").read_text(encoding="utf8"))
    columns = recipe_columns(recipe, groups)
    train, valid = load_fold(columns, encoder)
    baseline = aligned_scores(valid, base_predictions)
    model_dir = STUDY / model
    model_dir.mkdir(parents=True, exist_ok=True)
    write_configuration(model_dir / "config.json", dict(
        model=model, validation_day=DAY, train_days=[0, 1, 2], encoder=encoder, recipe=recipe,
        seen_features=VARIANTS, rate_smoothing=50, gap_days=1, original=config,
        baseline_oof=str(base_predictions.relative_to(ROOT)), cache=cache_directory().name,
    ))
    scores_by_variant = {"baseline": baseline}
    for variant, additions in VARIANTS.items():
        destination = model_dir / variant
        if not (destination / f"metrics_day_{DAY}.json").exists():
            start = perf_counter()
            predictions = classifier_scores(model, train, valid, [*columns, encoder, *additions], device)
            save_fold(destination, valid, predictions, dict(
                model=model, recipe=variant, day=DAY, encoder=encoder,
                runtime_seconds=round(perf_counter()-start, 1),
            ))
        scores_by_variant[variant] = aligned_scores(valid, destination / f"oof_day_{DAY}.parquet")
    report = evaluate(valid, scores_by_variant, model, encoder)
    report.to_csv(model_dir / "metrics_summary.csv", index=False)
    print(report[["model", "variant", "slice", "searches", "ndcg10", "delta_vs_baseline"]].to_string(index=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=list(BASELINES))
    args = parser.parse_args()
    for selected in (args.model,) if args.model else BASELINES:
        run(selected)
