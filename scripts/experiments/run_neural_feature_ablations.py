"""Compare each model's best tabular recipe with separately added E5 and MiniLM scores."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_neural_features import ENCODERS, STUDY, neural_cache
from .report_feature_ablations import paired_interval
from .run_b4_feature_ablations import (
    B4, STUDY as B4_STUDY, fit_b4, recipe_columns, save_fold, summarize_b4, write_configuration,
)
from .run_feature_ablations import (
    DAYS, KEYS, STUDY as BASE_STUDY, cache_directory, classifier_scores, rank_scores,
)


MODELS = ("b1_lambdarank", "b2_multiclass", "b3_two_binary", B4)


def baseline(model):
    study = B4_STUDY if model == B4 else BASE_STUDY
    table = summarize_b4(require_complete=True) if model == B4 else pd.read_csv(study / "metrics_summary.csv")
    candidates = table.loc[table.model.eq(model) & table.folds.eq(len(DAYS))]
    if candidates.empty:
        raise ValueError(f"No complete feature ablations for {model}")
    recipe = candidates.sort_values("oof_ndcg10", ascending=False).iloc[0].recipe
    return recipe, study / model


def aligned_scores(valid, path):
    oof = pd.read_parquet(path)
    pd.testing.assert_frame_equal(oof[KEYS], valid[KEYS].reset_index(drop=True))
    return oof.set_axis(valid.index)


def detach_feature(data, neural, encoder):
    values = neural.loc[data.index]
    pd.testing.assert_frame_equal(data[KEYS], values[KEYS])
    return data.assign(**{encoder: values[encoder]})


def run(model, encoders, days):
    recipe, base = baseline(model)
    original = json.loads((base / "config.json").read_text(encoding="utf8"))
    directory = STUDY / model
    directory.mkdir(parents=True, exist_ok=True)
    cache = cache_directory()
    write_configuration(directory / "config.json",
                        dict(model=model, baseline_recipe=recipe, original=original,
                             neural_cache=neural_cache().name, variants=list(ENCODERS)))
    groups = json.loads((cache / "columns.json").read_text(encoding="utf8"))
    columns = recipe_columns(recipe, groups)
    read_columns = [*KEYS, "target", *columns]
    for encoder in encoders:
        neural = pd.read_parquet(neural_cache() / f"{encoder}.parquet")
        variant = f"{recipe}_plus_{encoder}"
        for day in days:
            destination = directory / variant
            if (destination / f"metrics_day_{day}.json").exists():
                continue
            path = cache / f"day_{day}"
            train = detach_feature(pd.read_parquet(path / "train.parquet", columns=read_columns), neural, encoder)
            valid = detach_feature(pd.read_parquet(path / "validation.parquet", columns=read_columns), neural, encoder)
            comparison = aligned_scores(valid, base / recipe / f"oof_day_{day}.parquet")
            base_ndcg = ndcg_per_search(valid, comparison.score).mean()
            start = perf_counter()
            if model == B4:
                predictions = fit_b4(train, valid, columns+[encoder], original["device"])
            elif model == "b1_lambdarank":
                predictions = rank_scores(train, valid, columns+[encoder])
            else:
                predictions = classifier_scores(model, train, valid, columns+[encoder], original["device"])
            save_fold(destination, valid, predictions,
                      dict(model=model, recipe=variant, encoder=encoder, baseline_recipe=recipe,
                           day=day, baseline_ndcg10=base_ndcg, runtime_seconds=round(perf_counter()-start, 1)))


def summarize():
    cache = cache_directory()
    validation = {day: pd.read_parquet(cache / f"day_{day}/validation.parquet", columns=KEYS+["target"])
                  for day in DAYS}
    query_days = pd.concat([frame.groupby("search_id").day.first() for frame in validation.values()])
    daily, pooled, encoder_comparisons = [], [], []
    for model in MODELS:
        recipe, base = baseline(model)
        base_fold = {}
        for day, valid in validation.items():
            scores = aligned_scores(valid, base / recipe / f"oof_day_{day}.parquet")
            base_fold[day] = ndcg_per_search(valid, scores.score)
        by_encoder = {}
        for encoder in ENCODERS:
            variant = STUDY / model / f"{recipe}_plus_{encoder}"
            scores_by_day = []
            for day, valid in validation.items():
                out = aligned_scores(valid, variant / f"oof_day_{day}.parquet")
                ndcg = ndcg_per_search(valid, out.score)
                delta = ndcg - base_fold[day]
                row = dict(model=model, baseline_recipe=recipe, encoder=encoder, day=day,
                           active_searches=len(ndcg), ndcg10=ndcg.mean(),
                           baseline_ndcg10=base_fold[day].mean(), delta=delta.mean())
                if "score_action" in out:
                    row["ndcg10_action_only"] = ndcg_per_search(valid, out.score_action).mean()
                daily.append(row)
                scores_by_day.append(ndcg)
            ndcg = pd.concat(scores_by_day)
            by_encoder[encoder] = ndcg
            base_ndcg = pd.concat(base_fold.values())
            difference = ndcg - base_ndcg
            low, high = paired_interval(difference, query_days)
            pooled.append(dict(model=model, baseline_recipe=recipe, encoder=encoder,
                               active_searches=len(difference), baseline_ndcg10=base_ndcg.mean(),
                               ndcg10=ndcg.mean(), delta=difference.mean(), ci95_low=low, ci95_high=high,
                               positive_days=sum((scores-base_fold[day]).mean() > 0
                                                 for day, scores in zip(DAYS, scores_by_day))))
        difference = by_encoder["minilm"] - by_encoder["e5"]
        low, high = paired_interval(difference, query_days)
        encoder_comparisons.append(dict(model=model, comparison="minilm_minus_e5",
                                        delta=difference.mean(), ci95_low=low, ci95_high=high))
    pd.DataFrame(daily).to_csv(STUDY / "metrics_by_day.csv", index=False)
    pd.DataFrame(pooled).to_csv(STUDY / "metrics_summary.csv", index=False)
    pd.DataFrame(encoder_comparisons).to_csv(STUDY / "encoder_comparison.csv", index=False)
    print(pd.DataFrame(pooled).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*MODELS, "summary"))
    parser.add_argument("--encoders", choices=ENCODERS, nargs="+", default=ENCODERS)
    parser.add_argument("--days", choices=DAYS, nargs="+", type=int, default=DAYS)
    args = parser.parse_args()
    if args.model == "summary":
        summarize()
    else:
        run(args.model, args.encoders, args.days)
