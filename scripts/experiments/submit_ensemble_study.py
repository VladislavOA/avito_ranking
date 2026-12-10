"""Refit locked finalists on full train and prepare the three Stepik payloads."""
import argparse
import base64
import hashlib
import json
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd

from scripts.features import FEATURE_GROUPS, add_history, add_similarity, features
from scripts.generate_submission import save_submission
from scripts.pack_submission import INDEX_DTYPES, index_format, pack_submission
from scripts.validation import ndcg_per_search
from .ensemble_sources import CACHE, STUDY, Source, cache_test_encoder, catalog, feature_path, fill_text, predict
from .prepare_reranker_features import INNER_FOLDS, minilm_predict
from .run_b4_feature_ablations import recipe_columns
from .run_ensemble_study import Fold, apply_stack, blend, model_inputs, save_json, train_stack, validation
from .run_feature_ablations import KEYS, RECIPES, ROOT, SOURCE, cache_directory, write_parquet
from .run_neural_feature_ablations import detach_feature
from scripts.prepare_submission_features import TEST


def finalists():
    manifest = json.loads((STUDY / "sources.json").read_text())
    specs = json.loads((STUDY / "stepik_finalists.json").read_text())
    names = set.union(set(), *(model_inputs(spec) for spec in specs))
    return specs, {name: Source(**manifest[name]) for name in sorted(names)}


def prepare_tabular(sources):
    blocks = set().union(*(set(RECIPES[s.recipe]) for s in sources.values() if s.recipe))
    directory = CACHE / "full_tabular"
    directory.mkdir(parents=True, exist_ok=True)
    columns_file = directory / "columns.json"
    if columns_file.is_file() and blocks <= set(json.loads(columns_file.read_text())):
        if (directory / "train.parquet").is_file() and (directory / "test.parquet").is_file():
            return
    groups = json.loads((cache_directory() / "columns.json").read_text())
    train, test = pd.read_parquet(SOURCE), pd.read_parquet(TEST)
    selected = [name for name in FEATURE_GROUPS if name in blocks]
    x, v = features(train, selected), features(test, selected)
    if "tfidf" in blocks:
        add_similarity(train, test, x, v)
    if "historical_rates" in blocks:
        add_history(train, test, x, v)
    write_parquet(train[[*KEYS, "target"]].join(x.astype("float32")), directory / "train.parquet")
    write_parquet(test[KEYS].join(v.astype("float32")), directory / "test.parquet")
    save_json(columns_file, {key: value for key, value in groups.items() if key in blocks})


def prepare_full_minilm(require_train_scores=True):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from .benchmark_text_encoders import FILES, MODELS
    directory = CACHE / "full_minilm"
    train_path, test_path = directory / "train.parquet", directory / "test.parquet"
    if (not require_train_scores or train_path.is_file()) and test_path.is_file():
        return
    cols = [*KEYS, "query", "title", "query_available", "title_available"]
    train = pd.read_parquet(SOURCE, columns=[*cols, "target", "pctr"])
    test = pd.read_parquet(TEST, columns=cols)
    repo, revision = MODELS["minilm"]
    weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    if require_train_scores and not train_path.is_file():
        split = pd.util.hash_pandas_object(train.search_id, index=False).mod(INNER_FOLDS)
        parts = [minilm_predict(train.loc[split.ne(k)], train.loc[split.eq(k)],
                                weights, tokenizer, directory / f"inner_{k}") for k in range(INNER_FOLDS)]
        result = pd.concat(parts, verify_integrity=True).reindex(train.index)
        pd.testing.assert_frame_equal(train[KEYS], result[KEYS])
        write_parquet(result, train_path)
    if not test_path.is_file():
        result = minilm_predict(train, test, weights, tokenizer, directory / "outer")
        write_parquet(result, test_path)


def prediction_path(name):
    return CACHE / "test_predictions" / (name.replace("/", "__") + ".parquet")


def refit(name):
    _, sources = finalists()
    refit_source(sources[name])


def refit_source(source):
    path = prediction_path(source.name)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if source.family == "b0":
        raw = pd.read_parquet(TEST, columns=[*KEYS, "pctr"])
        result = raw[KEYS].assign(score=raw.pctr)
    elif source.family == "text":
        if source.model == "minilm_tuned":
            prepare_full_minilm(require_train_scores=False)
            raw = pd.read_parquet(CACHE / "full_minilm/test.parquet")
        else:
            raw = pd.read_parquet(cache_test_encoder(source.model))
        result = raw[KEYS].assign(score=fill_text(raw[source.model].to_numpy()))
    else:
        directory = CACHE / "full_tabular"
        groups = json.loads((directory / "columns.json").read_text())
        cols = recipe_columns(source.recipe, groups)
        train = pd.read_parquet(directory / "train.parquet", columns=[*KEYS, "target", *cols])
        valid = pd.read_parquet(directory / "test.parquet", columns=[*KEYS, *cols])
        for encoder in source.encoders:
            if encoder == "minilm_tuned":
                prepare_full_minilm()
                train_path = CACHE / "full_minilm/train.parquet"
                test_path = CACHE / "full_minilm/test.parquet"
            else:
                train_path = feature_path(encoder, 4, True)
                test_path = cache_test_encoder(encoder)
            train = detach_feature(train, pd.read_parquet(train_path), encoder)
            valid = detach_feature(valid, pd.read_parquet(test_path), encoder)
            cols.append(encoder)
        result = valid[KEYS].assign(score=predict(source, train, valid, cols)["score"])
    if not np.isfinite(result.score).all():
        raise ValueError(f"Invalid test scores from {source.name}")
    write_parquet(result, path)
    print(f"Ready test predictions for {source.name}", flush=True)


def check_packing(hold, score):
    frame = hold.frame
    text = pack_submission(frame[KEYS[:2]].assign(score=score))
    indices = np.frombuffer(zlib.decompress(base64.b64decode(text.splitlines()[2])),
                            dtype=INDEX_DTYPES[index_format(hold.sizes.max())])
    group = np.repeat(np.arange(len(hold.sizes)), np.minimum(hold.sizes, 10))
    ranked = hold.starts[group] + indices
    np.testing.assert_array_equal(ranked, hold.order(score)[hold.positions < 10])
    expected = ndcg_per_search(frame, pd.Series(score, index=frame.index))
    np.testing.assert_allclose(hold.metric(score), expected.reindex(hold.searches), atol=1e-12)


def load_test_fold(sources):
    raw = pd.read_parquet(TEST, columns=[*KEYS, "query", "user_history_present"])
    test = Fold(raw)
    for name in sources:
        scores = pd.read_parquet(prediction_path(name))
        pd.testing.assert_frame_equal(raw[KEYS], scores[KEYS])
        test.normalized[name, "raw"] = scores.score.loc[test.frame.index].to_numpy(np.float32)
    return test


def load_oof_folds(sources):
    folds = {}
    for day in (2, 3, 4):
        frame = Fold(validation(day))
        frame.load(sources, day)
        folds[day] = frame
    return folds


def build():
    specs, sources = finalists()
    prepare_tabular(sources)
    for name in sources:
        if not prediction_path(name).is_file():
            subprocess.run([sys.executable, "-m", "scripts.experiments.submit_ensemble_study", "refit", name],
                           cwd=ROOT, check=True)
    test = load_test_fold(sources)
    folds = load_oof_folds(sources)
    entries = []
    for position, spec in enumerate(specs, 1):
        if spec["family"] == "stack":
            fitted = train_stack(list(folds.values()), spec)
            score = apply_stack(test, spec, fitted)
        else:
            score = blend(test, spec)
        confirmation = pd.read_parquet(STUDY / "confirmation" / f"{spec['id']}.parquet")
        pd.testing.assert_frame_equal(confirmation[KEYS], folds[4].frame[KEYS])
        check_packing(folds[4], confirmation.score.to_numpy())
        name = f"ensemble-{position}-{spec['family']}-{spec['id']}"
        destination = ROOT / "submissions" / name
        metadata = dict(ensemble=spec, train_days=[0, 1, 2, 3, 4],
                        sources={key: vars(sources[key]) for key in sorted(model_inputs(spec))})
        if not destination.is_dir():
            save_submission(name, test.frame[KEYS[:2]].assign(score=score), metadata)
        payload = destination / "submission-top10.txt"
        digest = hashlib.sha256(payload.read_bytes()).hexdigest()
        saved = json.loads((destination / "metadata.json").read_text())
        if digest != saved["packed_sha256"] or saved["ensemble"] != spec:
            raise ValueError(f"Existing payload does not match {name}")
        entries.append(dict(attempt=position, name=name, path=payload.relative_to(ROOT).as_posix(),
                            local_ndcg10=spec["ndcg10"], family=spec["family"], sha256=digest))
    if len({x["sha256"] for x in entries}) != 3:
        raise ValueError("Finalists contain identical test payloads")
    save_json(STUDY / "stepik_uploads.json", entries)
    print(pd.DataFrame(entries)[["attempt", "name", "local_ndcg10"]].to_string(index=False), flush=True)


def record_stepik(values):
    entries = json.loads((STUDY / "stepik_uploads.json").read_text())
    if len(values) != 3 or not all(np.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Provide the three official NDCG@10 values in upload order")
    scored = [entry | {"stepik_ndcg10": value} for entry, value in zip(entries, values, strict=True)]
    winner = max(scored, key=lambda e: (e["stepik_ndcg10"], e["local_ndcg10"], -e["attempt"]))
    if hashlib.sha256((ROOT / winner["path"]).read_bytes()).hexdigest() != winner["sha256"]:
        raise ValueError("Winner's payload changed after the first submission")
    save_json(STUDY / "stepik_result.json", dict(results=scored, fourth_upload=winner))
    print(ROOT / winner["path"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    subs.add_parser("build")
    subs.add_parser("prepare")
    subs.add_parser("refit").add_argument("name")
    subs.add_parser("stepik-results").add_argument("scores", nargs=3, type=float)
    args = parser.parse_args()
    if args.stage == "build":
        build()
    elif args.stage == "prepare":
        prepare_tabular(catalog())
    elif args.stage == "refit":
        refit(args.name)
    else:
        record_stepik(args.scores)
