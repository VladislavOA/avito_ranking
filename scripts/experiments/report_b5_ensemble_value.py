"""Compare the best QuerySoftMax feature bundle with saved untuned baselines."""
import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_neural_features import STUDY as NEURAL_STUDY
from .report_feature_ablations import paired_interval
from .run_b5_feature_ablations import B5, ENCODER_VARIANTS, STUDY, summarize, variant_name
from .run_feature_ablations import DAYS, KEYS, RECIPES, ROOT, cache_directory
from .run_neural_feature_ablations import aligned_scores


BASELINES = {
    "b1_lambdarank_minilm": NEURAL_STUDY / "b1_lambdarank/item_revisit_plus_minilm",
    "b2_multiclass_minilm": NEURAL_STUDY / "b2_multiclass/all_groups_tfidf_plus_minilm",
    "b2_multiclass_minilm_e5": ROOT / "experiments/b2_combined_encoders/b2_multiclass/all_groups_tfidf_plus_minilm_e5",
    "b3_two_binary_e5": NEURAL_STUDY / "b3_two_binary/all_groups_tfidf_plus_e5",
    "b4_xgboost_pairwise_e5": NEURAL_STUDY / "b4_xgboost_pairwise/item_revisit_plus_e5",
}
B2 = "b2_multiclass_minilm"
B3 = "b3_two_binary_e5"
BLEND = "b2_b3_rank_50_50"
B5_WEIGHTS = (0.05, 0.10, 0.20, 0.50, 0.75, 0.90)


def positions(data, score):
    ordered = data[KEYS[:2]].assign(score=score).sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True],
    )
    return (ordered.groupby("search_id", sort=False).cumcount()+1).reindex(data.index)


def compare_top10(data, b5, reference, wins):
    active = data.search_id.isin(wins.index)
    b5_top = b5.le(10) & active
    ref_top = reference.le(10) & active
    only_b5 = b5_top & ~ref_top & data.target.gt(0)
    only_ref = ref_top & ~b5_top & data.target.gt(0)
    return dict(shared_slots=int((b5_top & ref_top).sum()), slots=int(ref_top.sum()),
                same_first=int((b5.eq(1) & reference.eq(1) & active).sum()),
                b5_only_actions=int(only_b5.sum()), reference_only_actions=int(only_ref.sum()),
                b5_only_contacts=int((only_b5 & data.target.eq(3)).sum()),
                reference_only_contacts=int((only_ref & data.target.eq(3)).sum()),
                b5_wins=int(wins.gt(1e-12).sum()), b5_losses=int(wins.lt(-1e-12).sum()),
                queries=len(wins))


def main():
    summary = summarize()
    selected = summary.iloc[0].recipe
    best_tabular = summary.loc[summary.recipe.isin(RECIPES)].iloc[0].recipe
    expected = set(RECIPES) | {variant_name(recipe, encoders)
                               for recipe in (best_tabular, "all_groups_tfidf")
                               for encoders in ENCODER_VARIANTS}
    if not expected.issubset(summary.recipe):
        raise ValueError("Complete the feature search before the ensemble analysis")
    paths = {**BASELINES, B5: STUDY / B5 / selected}
    daily, diversity, query_days, differences, differences_to_b5 = [], [], [], {}, {}
    for day in DAYS:
        valid = pd.read_parquet(cache_directory() / f"day_{day}/validation.parquet",
                                columns=[*KEYS, "target", "pctr"])
        scores = {"b0_pctr": valid.pctr, **{
            model: aligned_scores(valid, path / f"oof_day_{day}.parquet").score for model, path in paths.items()
        }}
        ranks = pd.DataFrame({model: scores[model] for model in (B2, B3, B5)}).groupby(
            valid.search_id, sort=False,
        ).rank(pct=True)
        blend_scores = .5*ranks[B2] + .5*ranks[B3]
        scores[BLEND] = blend_scores
        for weight in B5_WEIGHTS:
            scores[f"{BLEND}_b5_{weight:.2f}"] = (1-weight)*blend_scores + weight*ranks[B5]
        metrics = {model: ndcg_per_search(valid, values) for model, values in scores.items()}
        query_days.append(valid.groupby("search_id").day.first())
        for model, values in metrics.items():
            mean = values.mean()
            against = BLEND if model.startswith(f"{BLEND}_b5_") else B2
            delta = values - metrics[against]
            daily.append(dict(model=model, day=day, active_searches=len(values), ndcg10=mean,
                              reference=against, delta=delta.mean(),
                              delta_vs_b5=(values-metrics[B5]).mean()))
            differences.setdefault(model, []).append(delta)
            differences_to_b5.setdefault(model, []).append(values-metrics[B5])
        b5_position = positions(valid, scores[B5])
        for model in ("b0_pctr", *BASELINES, BLEND):
            diversity.append(dict(reference=model, day=day,
                                  **compare_top10(valid, b5_position, positions(valid, scores[model]),
                                                  metrics[B5]-metrics[model])))
    daily = pd.DataFrame(daily)
    daily.to_csv(STUDY / "comparison_by_day.csv", index=False)
    pooled = []
    days = pd.concat(query_days)
    for model, group in daily.groupby("model", sort=False):
        delta = pd.concat(differences[model])
        lo, hi = paired_interval(delta, days)
        b5_delta = pd.concat(differences_to_b5[model])
        b5_low, b5_high = paired_interval(b5_delta, days)
        pooled.append(dict(model=model, recipe=selected if model == B5 else "", reference=group.reference.iloc[0],
                           ndcg10=(group.ndcg10*group.active_searches).sum()/len(delta), delta=delta.mean(),
                           ci95_low=lo, ci95_high=hi, positive_days=int(group.delta.gt(0).sum()),
                           delta_vs_b5=b5_delta.mean(), b5_ci95_low=b5_low, b5_ci95_high=b5_high))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(STUDY / "comparison_summary.csv", index=False)
    detailed = pd.DataFrame(diversity)
    detailed.to_csv(STUDY / "diversity_by_day.csv", index=False)
    summed = detailed.drop(columns="day").groupby("reference", sort=False).sum()
    summed["top10_overlap"] = summed.shared_slots / summed.slots
    summed["top1_agreement"] = summed.same_first / summed.queries
    summed.to_csv(STUDY / "diversity_summary.csv")
    print(f"Best B5 bundle: {selected}\n{pooled.to_string(index=False)}", flush=True)
    print(summed.to_string(), flush=True)


if __name__ == "__main__":
    main()
