"""Report paired uncertainty and target-specific slices for the ablation leaders."""
import numpy as np
import pandas as pd

from scripts.validation import ndcg_per_search
from .run_feature_ablations import DAYS, KEYS, RECIPES, SOURCE, STUDY, summarize


def paired_interval(delta, days):
    rng = np.random.default_rng(42)
    totals = np.zeros(2000)
    for _, group in delta.groupby(days):
        values = group.to_numpy()
        for start in range(0, len(totals), 100):
            totals[start:start+100] += rng.choice(values, size=(100, len(values))).sum(axis=1)
    return np.quantile(totals / len(delta), [.025, .975])


def recipe_scores(data, directory, score_column="score"):
    by_day = []
    for day in DAYS:
        valid = data.loc[data.day.eq(day)].reset_index(drop=True)
        oof = pd.read_parquet(directory / f"oof_day_{day}.parquet")
        if not valid[KEYS].equals(oof[KEYS]):
            raise ValueError(f"OOF candidates differ for {directory} day {day}")
        by_day.append(ndcg_per_search(valid, oof[score_column]))
    return pd.concat(by_day)


def main():
    summarize()
    summary = pd.read_csv(STUDY / "metrics_summary.csv")
    expected = {"b1_lambdarank", "b2_multiclass", "b3_two_binary"}
    if set(summary.model) != expected or len(summary) != len(expected)*len(RECIPES) or not summary.folds.eq(len(DAYS)).all():
        raise ValueError("Complete the three validation days for every model and recipe before reporting")
    data = pd.read_parquet(SOURCE, columns=KEYS + ["target", "pctr", "user_item_views_7d"])
    data = data.loc[data.day.isin(DAYS)]
    queries = data.groupby("search_id").agg(day=("day", "first"), peak=("target", "max"),
                                           previous_views=("user_item_views_7d", "max"))
    raw = ndcg_per_search(data, data.pctr)
    rows = []
    model_leaders = {}
    for model, scores in summary.loc[summary.folds.eq(len(DAYS))].groupby("model"):
        leader = scores.sort_values("oof_ndcg10", ascending=False).iloc[0].recipe
        model_directory = STUDY / model
        baseline = recipe_scores(data, model_directory / "pctr")
        scores = recipe_scores(data, model_directory / leader)
        model_leaders[model] = scores
        for control, reference in [("raw_pctr", raw), ("model_pctr", baseline)]:
            delta = scores - reference
            lo, hi = paired_interval(delta, queries.day)
            contact = queries.peak.eq(3).reindex(delta.index)
            revisit = queries.previous_views.gt(0).reindex(delta.index)
            rows.append(dict(model=model, recipe=leader, control=control,
                             delta=delta.mean(), ci95_low=lo, ci95_high=hi,
                             delta_contact=delta[contact].mean(), delta_revisit=delta[revisit].mean()))
        if model == "b3_two_binary":
            action = recipe_scores(data, model_directory / leader, "score_action")
            delta = scores - action
            lo, hi = paired_interval(delta, queries.day)
            rows.append(dict(model=model, recipe=leader, control="action_only",
                             delta=delta.mean(), ci95_low=lo, ci95_high=hi,
                             delta_contact=delta[contact].mean(), delta_revisit=delta[revisit].mean()))
    pd.DataFrame(rows).to_csv(STUDY / "leader_diagnostics.csv", index=False)
    b3_vs_b2 = model_leaders["b3_two_binary"] - model_leaders["b2_multiclass"]
    lo, hi = paired_interval(b3_vs_b2, queries.day)
    pd.DataFrame([dict(model="b3_two_binary", control="b2_multiclass", delta=b3_vs_b2.mean(),
                       ci95_low=lo, ci95_high=hi)]).to_csv(STUDY / "classifier_comparison.csv", index=False)

    pairs = []
    for model in summary.model.unique():
        model_directory = STUDY / model
        full = recipe_scores(data, model_directory / "all_groups")
        for variant in ("without_user_history", "all_groups_tfidf", "all_groups_historical_rates"):
            alternative = recipe_scores(data, model_directory / variant)
            gain = alternative - full
            lo, hi = paired_interval(gain, queries.day)
            pairs.append(dict(model=model, recipe=variant, control="all_groups",
                              delta=gain.mean(), ci95_low=lo, ci95_high=hi))
    pd.DataFrame(pairs).to_csv(STUDY / "extension_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
