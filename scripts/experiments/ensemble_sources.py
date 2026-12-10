"""Reusable OOF sources and full-data refits for the ensemble study."""
import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from scripts.prepare_submission_features import TEST, prepare_test_minilm, test_minilm_path
from .benchmark_text_encoders import FILES, MODELS
from .prepare_e5_base import MODEL as E5_BASE, REVISION as E5_REVISION, cache_path
from .prepare_neural_features import e5_scores, neural_cache
from .prepare_reranker_features import CACHE as TEXT_CACHE, available_text, minilm_paths, ranked_pairs, write_feature
from .run_b4_feature_ablations import B4, fit_b4, recipe_columns
from .run_b5_extended_tuning import SAMPLING
from .run_b5_feature_ablations import B5, RANKER_PARAMS, fit_ranker_model
from .run_e5_base_ablations import B2, B3, load_features
from .run_feature_ablations import CAT_COLUMNS, CAT_PARAMS, DAYS, KEYS, RECIPES, ROOT, SOURCE
from .run_feature_ablations import classifier_scores, write_parquet
from .run_neural_feature_ablations import aligned_scores, detach_feature
from .run_reranking_pilots import CACHE as PILOT_CACHE, TEXT_MODELS, score_pairs


STUDY = ROOT / "experiments/ensemble_study"
CACHE = STUDY / "cache"
RECIPE = "all_groups_tfidf"
ANCHOR = "b5/ensemble_bge_add"
FAMILIES = {B2: "b2", B3: "b3", B4: "b4", B5: "b5"}


@dataclass(frozen=True)
class Source:
    name: str
    family: str
    model: str
    recipe: str = ""
    encoders: tuple = ()
    directory: str = ""
    filename: str = "oof_day_{day}.parquet"
    contact_weight: int = 2
    profile: dict | None = None

    def path(self, day):
        return ROOT / self.directory / self.filename.format(day=day)


def catalog():
    found = {}

    def add(model, name, recipe, encoders, path, filename="oof_day_{day}.parquet", **kwargs):
        s = Source(f"{FAMILIES[model]}/{name}", FAMILIES[model], model, recipe, tuple(encoders),
                   path.relative_to(ROOT).as_posix(), filename, **kwargs)
        if all(s.path(day).exists() for day in DAYS):
            found[s.name] = s

    for study in ("feature_ablations", "b4_feature_ablations", "neural_feature_ablations",
                  "b5_feature_ablations", "b2_combined_encoders", "e5_base_ablations"):
        for model in FAMILIES:
            for path in sorted((ROOT / "experiments" / study / model).glob("*")):
                recipe, _, suffix = path.name.partition("_plus_")
                if recipe not in RECIPES:
                    continue
                encoders = suffix.replace("e5_base", "e5-base").split("_") if suffix else []
                encoders = [x.replace("e5-base", "e5_base") for x in encoders]
                if set(encoders) <= {"minilm", "e5", "e5_base"}:
                    add(model, path.name, recipe, encoders, path)
    for model, baseline in ((B2, ("minilm",)), (B5, ("minilm", "e5"))):
        for name, variant, features in (
            ("ensemble_bge_add", "add_bge", (*baseline, "bge")),
            ("ensemble_bge_replace", "replace_minilm_bge", ("bge", *baseline[1:])),
            ("ensemble_tuned_replace", "replace_minilm_tuned", ("minilm_tuned", *baseline[1:])),
        ):
            add(model, name, RECIPE, features, ROOT / "experiments/reranker_feature_ablations" / model / variant)
    tuned = ROOT / "experiments/b5_extended_tuning"
    for profile in json.loads((tuned / "finalists.json").read_text()):
        candidate = profile["candidate"]
        add(B5, candidate, RECIPE, ("minilm", "e5"), tuned / "oof" / candidate / "seed_42",
            "day_{day}.parquet", profile=profile)
    tuned = ROOT / "experiments/catboost_tuning"
    heads = json.loads((tuned / "shortlist.json").read_text())
    for model, key, encoder in ((B2, "b2", "minilm"), (B3, "b3", "e5")):
        for profile in heads[key]:
            candidate = profile["id"]
            add(model, candidate, RECIPE, (encoder,), tuned / "oof" / candidate / "seed_42",
                "day_{day}.parquet", profile=profile, contact_weight=profile.get("weight", 2))
    for name in EXPANSIONS:
        s = EXPANSIONS[name]
        if all(s.path(day).is_file() for day in DAYS):
            found[name] = s
    for name in ("minilm", "e5", "e5_base", "bge", "minilm_tuned"):
        found[f"text/{name}"] = Source(f"text/{name}", "text", name)
    found["b0/pctr"] = Source("b0/pctr", "b0", "pctr")
    for s in list(found.values()):
        if s.model == B3 and not s.profile and s.name in {"b3/all_groups_tfidf_plus_e5", "b3/ensemble_bge"}:
            for weight in (1, 3, 4):
                fields = asdict(s) | {"name": f"{s.name}_contact_{weight}", "contact_weight": weight}
                found[fields["name"]] = Source(**fields)
    return found


def expansion(model, name, recipe, features, profile=None):
    family = FAMILIES[model]
    return Source(f"{family}/{name}", family, model, recipe, features,
                  (STUDY / "expansion" / family / name).relative_to(ROOT).as_posix(), profile=profile)


EXPANSIONS = {s.name: s for s in (
    expansion(B3, "ensemble_bge", RECIPE, ("e5", "bge")),
    expansion(B4, "ensemble_bge", "item_revisit", ("bge",)),
    expansion(B5, "ensemble_bge_seed2026", RECIPE, ("minilm", "e5", "bge"), {"random_seed": 2026}),
    expansion(B2, "ensemble_bge_seed2026", RECIPE, ("minilm", "bge"), {"random_seed": 2026}),
)}


def feature_path(name, day, training):
    if name == "minilm_tuned":
        return minilm_paths(day)[not training]
    if name == "bge":
        return TEXT_CACHE / "bge.parquet"
    if name == "e5_base":
        return cache_path()
    return neural_cache() / f"{name}.parquet"


def text_values(source, frame, day):
    raw = pd.read_parquet(feature_path(source.model, day, False))
    values = detach_feature(frame, raw, source.model)[source.model].to_numpy()
    return fill_text(values)


def fill_text(values):
    # Rank missing text below scored candidates, independently of the day or split.
    return np.nan_to_num(values, nan=-1.e6)


def oof(source, frame, day):
    if source.family == "b0":
        return frame.pctr.to_numpy()
    if source.family == "text":
        return text_values(source, frame, day)
    scores = aligned_scores(frame, source.path(day))
    if source.model == B3 and {"score_action", "score_contact"} <= set(scores):
        return (scores.score_action + source.contact_weight * scores.score_contact).to_numpy()
    return scores.score.to_numpy()


def predict(source, train, valid, columns):
    profile = source.profile or {}
    if source.model == B4:
        return fit_b4(train, valid, columns, "GPU")
    if source.model == B5:
        params = RANKER_PARAMS | {k: profile[k] for k in (
            "depth", "one_hot_max_size", "border_count", "learning_rate", "l2_leaf_reg", "random_seed",
        ) if k in profile}
        if "trees" in profile:
            params.update(iterations=profile["trees"])
        if "beta" in profile:
            params["loss_function"] = (f"QuerySoftMax:beta={profile['beta']:.10g}"
                                       if profile["beta"] != 1 else "QuerySoftMax")
        if "sampling" in profile:
            params.update(SAMPLING[profile["sampling"]])
        if profile.get("active_train_only"):
            train = train.loc[train.search_id.isin(train.loc[train.target.gt(0), "search_id"])]
        model, pool = fit_ranker_model(train, valid, columns, params)
        return {"score": model.predict(pool)}
    if not profile and source.contact_weight == 2:
        return classifier_scores(source.model, train, valid, columns, "GPU")
    from catboost import CatBoostClassifier, Pool
    cat = [c for c in CAT_COLUMNS if c in columns]
    x, v = train[columns].copy(), valid[columns].copy()
    for c in cat:
        x[c] = x[c].fillna(-1).astype("int64")
        v[c] = v[c].fillna(-1).astype("int64")

    def fit(head, y, loss):
        params = CAT_PARAMS | dict(task_type="GPU", loss_function=loss, use_best_model=False)
        if head in profile:
            depth, l2, lr, trees = profile[head]
            params.update(depth=depth, l2_leaf_reg=l2, learning_rate=lr, iterations=trees)
        params.update(random_seed=profile.get("random_seed", 42))
        model = CatBoostClassifier(**params).fit(Pool(x, y, cat_features=cat))
        return model.predict_proba(Pool(v, cat_features=cat)), model.classes_

    if source.model == B2:
        probs, labels = fit("multiclass", train.target, "MultiClass")
        return {"score": probs @ labels.astype(float)}
    action = fit("action", train.target.gt(0).astype("int8"), "Logloss")[0][:, 1]
    contact = fit("contact", train.target.eq(3).astype("int8"), "Logloss")[0][:, 1]
    return {"score": action + source.contact_weight*contact, "score_action": action, "score_contact": contact}


def expand(name, day):
    s = EXPANSIONS[name]
    dest = s.path(day)
    if dest.is_file():
        return
    train, valid, cols = load_features(s.recipe, [x for x in s.encoders if x != "bge"], day)
    bge = pd.read_parquet(TEXT_CACHE / "bge.parquet")
    train, valid = [detach_feature(frame, bge, "bge") for frame in (train, valid)]
    cols.extend(x for x in s.encoders if x not in cols)
    result = predict(s, train, valid, cols)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(valid[KEYS].assign(**result).reset_index(drop=True), dest)
    print(f"Finished {name} on day {day}", flush=True)


def cache_test_encoder(name):
    if name == "minilm":
        prepare_test_minilm()
        return test_minilm_path()
    dest = CACHE / f"test_{name}.parquet"
    if dest.is_file():
        return dest
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    data = pd.read_parquet(TEST, columns=[*KEYS, "query", "title", "query_available", "title_available"])
    text = available_text(data)
    if name == "bge":
        repo, revision = TEXT_MODELS[name]
        weights = PILOT_CACHE / "weights/bge"
        if not (weights / "model.safetensors").is_file():
            weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            weights, dtype=torch.float16, local_files_only=True, use_safetensors=True,
        ).eval().to("cuda")
        pairs = ranked_pairs(text)
        chunks = CACHE / "test_bge_chunks"
        chunks.mkdir(parents=True, exist_ok=True)
        score = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(pairs), 65536):
            chunk = pairs.iloc[start:start+65536]
            path = chunks / f"pairs_{start:07d}.parquet"
            if path.is_file():
                cached = pd.read_parquet(path)
                pd.testing.assert_frame_equal(cached[list(chunk.columns)], chunk)
                values = cached.bge.to_numpy()
            else:
                values = score_pairs(model, tokenizer, chunk, name, 256)
                write_parquet(chunk.assign(bge=values), path)
            score[start:start+len(chunk)] = values
            print(f"Test BGE {start+len(chunk):,}/{len(pairs):,} pairs", flush=True)
        write_feature(data, text, pairs.assign(bge=score), name, dest)
    else:
        repo, revision = MODELS["e5"] if name == "e5" else (E5_BASE, E5_REVISION)
        weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        model = AutoModel.from_pretrained(weights, dtype=torch.float16, local_files_only=True,
                                          use_safetensors=True).eval().to("cuda")
        score = pd.Series(e5_scores(model, tokenizer, text), index=text.index)
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(data[KEYS].assign(**{name: score}), dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["expand", "test-text"])
    parser.add_argument("name")
    parser.add_argument("--day", type=int, choices=DAYS)
    a = parser.parse_args()
    if a.stage == "expand":
        expand(a.name, a.day)
    else:
        cache_test_encoder(a.name)
