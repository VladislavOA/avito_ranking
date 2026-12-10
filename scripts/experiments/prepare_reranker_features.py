"""Cache BGE scores and leakage-safe MiniLM features for the encoder ablations."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .run_b4_feature_ablations import write_configuration
from .run_feature_ablations import DAYS, KEYS, ROOT, SOURCE, cache_directory, write_parquet
from .run_reranking_pilots import (
    CACHE as PILOT_CACHE, FLAGS, SEED, STUDY as PILOT_STUDY, TEXT_COLUMNS, TEXT_MODELS,
    clean_text, score_pairs, train_minilm,
)


STUDY = ROOT / "experiments/reranker_feature_ablations"
CACHE = STUDY / "cache"
BGE_CHUNK = 65536
BGE_BATCH = 256
INNER_FOLDS = 3
TUNED = "minilm_tuned"


def source_text(with_labels=False):
    cols = [*KEYS, *TEXT_COLUMNS, *FLAGS]
    if with_labels:
        cols.extend(["target", "pctr"])
    return pd.read_parquet(SOURCE, columns=cols)


def available_text(data):
    return clean_text(data.loc[data.query_available & data.title_available, [*KEYS, *TEXT_COLUMNS]])


def ranked_pairs(text):
    pairs = text[TEXT_COLUMNS].drop_duplicates(ignore_index=True)
    length = pairs["query"].str.len() + pairs["title"].str.len()
    return pairs.loc[length.sort_values(kind="stable").index].reset_index(drop=True)


def put_scores(text, pairs, feature):
    values = text[TEXT_COLUMNS].merge(pairs, on=TEXT_COLUMNS, how="left", validate="many_to_one")
    if not np.isfinite(values[feature]).all():
        raise ValueError(f"Missing or invalid {feature} for available text")
    return pd.Series(values[feature].to_numpy(dtype=np.float32), index=text.index, name=feature)


def reusable_bge(pairs, text):
    meta_path = PILOT_STUDY / "bge.json"
    score_path = PILOT_STUDY / "oof/bge_day_3.parquet"
    if not meta_path.is_file() or not score_path.is_file():
        return pairs.assign(bge=np.nan)
    repo, revision = TEXT_MODELS["bge"]
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    if (meta["repo"], meta["revision"], meta["max_length"]) != (repo, revision, 96):
        raise ValueError("Pilot BGE used different weights or context length")
    saved = pd.read_parquet(score_path).rename(columns={"score": "bge"})
    measured = text.loc[text.day.eq(3)].merge(saved, on=KEYS, validate="one_to_one")
    unique = measured[[*TEXT_COLUMNS, "bge"]].drop_duplicates()
    return pairs.merge(unique, on=TEXT_COLUMNS, how="left", validate="one_to_one")


def write_feature(data, text, pairs, feature, path):
    values = put_scores(text, pairs, feature)
    result = data[KEYS].assign(**{feature: values})
    expected = (data.query_available & data.title_available).to_numpy(dtype=bool)
    if not np.array_equal(result[feature].notna().to_numpy(), expected):
        raise ValueError(f"Invalid coverage for {feature}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(result, path)


def prepare_bge():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    destination = CACHE / "bge.parquet"
    metadata = STUDY / "bge.json"
    if destination.is_file() and metadata.is_file():
        return
    start = perf_counter()
    repo, revision = TEXT_MODELS["bge"]
    weights = PILOT_CACHE / "weights/bge"
    if not (weights / "model.safetensors").is_file():
        weights = snapshot_download(
            repo, revision=revision, local_dir=weights,
            allow_patterns=["config.json", "*tokenizer*.json", "*.model", "*tokens_map.json", "*.safetensors"],
        )
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        weights, dtype=torch.float16, use_safetensors=True, local_files_only=True,
    ).eval().to("cuda")
    data = source_text()
    text = available_text(data)
    pairs = reusable_bge(ranked_pairs(text), text)
    missing = pairs.index[pairs.bge.isna()]
    directory = CACHE / "bge_chunks"
    directory.mkdir(parents=True, exist_ok=True)
    write_configuration(directory / "config.json", dict(repo=repo, revision=revision,
                        fold_cache=cache_directory().name, pairs=len(pairs), new_pairs=len(missing),
                        batch_size=BGE_BATCH, chunk_size=BGE_CHUNK, max_length=96))
    print(f"BGE reusing {len(pairs)-len(missing):,} of {len(pairs):,} distinct pairs.", flush=True)
    for first in range(0, len(missing), BGE_CHUNK):
        indices = missing[first:first+BGE_CHUNK]
        path = directory / f"pairs_{first:07d}.parquet"
        if path.is_file():
            part = pd.read_parquet(path)
            if not part.index.equals(indices):
                raise ValueError(f"Unaligned BGE cache at {path}")
        else:
            scores = score_pairs(model, tokenizer, pairs.loc[indices], "bge", BGE_BATCH)
            part = pd.DataFrame({"bge": scores}, index=indices)
            write_parquet(part, path)
            print(f"BGE {first+len(indices):,}/{len(missing):,} new pairs in {perf_counter()-start:.1f}s", flush=True)
        pairs.loc[indices, "bge"] = part.bge
    write_feature(data, text, pairs, "bge", destination)
    info = dict(repo=repo, revision=revision, rows=len(data), pairs=len(pairs),
                reused_pairs=len(pairs)-len(missing), batch_size=BGE_BATCH, max_length=96,
                dtype="float16", seconds=round(perf_counter()-start, 1))
    metadata.write_text(json.dumps(info, indent=2), encoding="utf8")


def minilm_predict(training_pool, held_out, original_weights, tokenizer, directory):
    import torch
    from transformers import AutoModelForSequenceClassification

    directory.mkdir(parents=True, exist_ok=True)
    predictions = directory / "predictions.parquet"
    if predictions.is_file():
        saved = pd.read_parquet(predictions)
        pd.testing.assert_frame_equal(saved[KEYS], held_out[KEYS])
        return saved
    if training_pool.search_id.isin(held_out.search_id).any():
        raise ValueError("MiniLM training and scoring share search IDs")
    eligible = training_pool.query_available & training_pool.title_available
    checkpoint = directory / "checkpoint"
    if checkpoint.with_suffix(".json").is_file() and (checkpoint / "model.safetensors").is_file():
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, dtype=torch.float16, use_safetensors=True, local_files_only=True,
        ).eval().to("cuda")
    else:
        print(f"Train MiniLM {directory.parent.name}/{directory.name}: "
              f"{training_pool.search_id.nunique():,} search groups.", flush=True)
        model, _ = train_minilm(original_weights, tokenizer, training_pool.loc[eligible], checkpoint)
    text = available_text(held_out)
    pairs = ranked_pairs(text)
    scores = score_pairs(model, tokenizer, pairs, TUNED, batch_size=192)
    write_feature(held_out, text, pairs.assign(**{TUNED: scores}), TUNED, predictions)
    print(f"MiniLM {directory.parent.name}/{directory.name}: "
          f"{len(held_out):,} held-out candidates scored.", flush=True)
    return pd.read_parquet(predictions)


def minilm_paths(day):
    directory = CACHE / TUNED / f"day_{day}"
    return directory / "train.parquet", directory / "validation.parquet"


def prepare_minilm(day):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from .benchmark_text_encoders import FILES, MODELS

    train_path, valid_path = minilm_paths(day)
    directory = train_path.parent
    metadata = STUDY / f"minilm_day_{day}.json"
    if train_path.is_file() and valid_path.is_file() and metadata.is_file():
        return
    start = perf_counter()
    cache = cache_directory() / f"day_{day}"
    source = source_text(with_labels=True)
    groups = {}
    for part in ("train", "validation"):
        fold = pd.read_parquet(cache / f"{part}.parquet", columns=[*KEYS, "target"])
        groups[part] = source.loc[fold.index]
        pd.testing.assert_frame_equal(fold[KEYS], groups[part][KEYS])
        if not np.array_equal(fold.target, groups[part].target):
            raise ValueError("Prepared MiniLM data differ from the CatBoost fold")
    train, valid = groups["train"], groups["validation"]
    if train.day.max() >= day-1 or not valid.day.eq(day).all():
        raise ValueError(f"Unexpected time split for day {day}")
    assignments = pd.util.hash_pandas_object(train.search_id, index=False).mod(INNER_FOLDS).astype("int8")
    by_search = train[["search_id"]].assign(inner_fold=assignments).drop_duplicates("search_id")
    directory.mkdir(parents=True, exist_ok=True)
    write_parquet(by_search.reset_index(drop=True), directory / "inner_folds.parquet")
    repo, revision = MODELS["minilm"]
    original_weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
    tokenizer = AutoTokenizer.from_pretrained(original_weights, local_files_only=True)
    parts = []
    for fold in range(INNER_FOLDS):
        held_out = assignments.eq(fold)
        score = minilm_predict(train.loc[~held_out], train.loc[held_out], original_weights, tokenizer,
                               directory / f"inner_{fold}")
        parts.append(score)
    oof = pd.concat(parts, verify_integrity=True).reindex(train.index)
    pd.testing.assert_frame_equal(oof[KEYS], train[KEYS])
    write_parquet(oof, train_path)
    outer = minilm_predict(train, valid, original_weights, tokenizer, directory / "outer")
    write_parquet(outer, valid_path)
    info = dict(repo=repo, revision=revision, day=day, inner_folds=INNER_FOLDS,
                split="search_id_hash", outer_train_days=sorted(map(int, train.day.unique())),
                train_rows=len(train), validation_rows=len(valid), seed=SEED,
                seconds=round(perf_counter()-start, 1))
    metadata.write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=["bge", TUNED])
    parser.add_argument("--day", type=int, choices=DAYS)
    args = parser.parse_args()
    if args.encoder == "bge":
        prepare_bge()
    elif args.day is not None:
        prepare_minilm(args.day)
    else:
        parser.error("--day is required for MiniLM cross-fitting")
