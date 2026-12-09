"""Cache frozen E5 cosine and MiniLM relevance scores for the training candidates."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from .run_feature_ablations import KEYS, ROOT, SOURCE, write_parquet


STUDY = ROOT / "experiments/neural_feature_ablations"
BATCH_SIZE = 128
MAX_LENGTH = 96
ENCODERS = ("e5", "minilm")


def neural_cache():
    signature = hashlib.sha256(Path(__file__).read_bytes())
    stat = SOURCE.stat()
    signature.update(f"{stat.st_size}:{stat.st_mtime_ns}:{version('torch')}:{version('transformers')}".encode())
    signature.update(Path(__file__).with_name("benchmark_text_encoders.py").read_bytes())
    return STUDY / "cache" / signature.hexdigest()[:16]


def encode(model, tokenizer, fields, is_encoder, embedding_size=1):
    from .benchmark_text_encoders import inference

    output = np.empty((len(fields[0]), embedding_size), dtype=np.float16 if is_encoder else np.float32)
    for start in range(0, len(output), BATCH_SIZE):
        end = start+BATCH_SIZE
        batch = tokenizer(*(field[start:end] for field in fields), padding=True,
                          truncation=True, max_length=MAX_LENGTH, pad_to_multiple_of=8,
                          return_tensors="pt")
        output[start:end] = inference(model, batch, is_encoder).numpy()
        if end % 262144 == 0:
            print(f"Encoded {end:,}/{len(output):,}", flush=True)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite neural model outputs")
    return output


def e5_scores(model, tokenizer, text):
    query_ids, queries = pd.factorize(text["query"], sort=False)
    title_ids, titles = pd.factorize(text["title"], sort=False)
    size = model.config.hidden_size
    print(f"E5 encoding {len(queries):,} distinct queries and {len(titles):,} titles", flush=True)
    query_vectors = encode(model, tokenizer, (("query: " + queries).tolist(),), True, size)
    scores = np.empty(len(text), dtype=np.float32)
    order = np.argsort(title_ids, kind="stable")
    sorted_title_ids = title_ids[order]
    chunk_size = 16384
    for start in range(0, len(titles), chunk_size):
        end = start+chunk_size
        title_vectors = encode(model, tokenizer, (("passage: " + titles[start:end]).tolist(),), True, size)
        left, right = np.searchsorted(sorted_title_ids, [start, end])
        for offset in range(left, right, chunk_size):
            rows = order[offset:min(offset+chunk_size, right)]
            scores[rows] = np.einsum("ij,ij->i", query_vectors[query_ids[rows]],
                                     title_vectors[title_ids[rows]-start], dtype=np.float32)
        if end % 262144 == 0:
            print(f"Encoded {end:,}/{len(titles):,} titles", flush=True)
    return scores


def minilm_scores(model, tokenizer, text):
    pairs = text.drop_duplicates().reset_index(drop=True)
    print(f"MiniLM scoring {len(pairs):,} distinct query/title pairs", flush=True)
    fields = (pairs["query"].tolist(), pairs.title.tolist())
    pairs = pairs.assign(score=encode(model, tokenizer, fields, False).ravel())
    return text.merge(pairs, on=["query", "title"], how="left", sort=False,
                      validate="many_to_one").score.to_numpy()


def prepare(name):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    from .benchmark_text_encoders import FILES, MODELS

    if not torch.cuda.is_available():
        raise ValueError("CUDA is required to prepare neural features")
    cache = neural_cache()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.parquet"
    if path.exists():
        print(f"Using {path}", flush=True)
        return
    repo, revision = MODELS[name]
    weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
    data = pd.read_parquet(SOURCE, columns=KEYS+["query", "title", "query_available", "title_available"])
    eligible = data.query_available & data.title_available
    text = data.loc[eligible, ["query", "title"]].apply(
        lambda column: column.str.replace("[скрыто]", " ", regex=False).str.strip())
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    is_encoder = name == "e5"
    loader = AutoModel if is_encoder else AutoModelForSequenceClassification
    model = loader.from_pretrained(weights, dtype=torch.float16, use_safetensors=True,
                                   local_files_only=True).eval().to("cuda")
    start = perf_counter()
    score = e5_scores(model, tokenizer, text) if is_encoder else minilm_scores(model, tokenizer, text)
    result = data[KEYS].assign(**{name: pd.Series(score, index=text.index, dtype="float32")})
    if not np.array_equal(result[name].notna().to_numpy(), eligible.to_numpy(dtype=bool)):
        raise ValueError("Neural feature coverage differs from available-text flags")
    write_parquet(result, path)
    metadata = dict(repo=repo, revision=revision, rows=len(result), scored=int(eligible.sum()),
                    device=torch.cuda.get_device_name(), batch_size=BATCH_SIZE, max_length=MAX_LENGTH,
                    inference_dtype="float16", feature_dtype="float32",
                    runtime_seconds=round(perf_counter()-start, 1))
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    print(metadata, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    prepare(parser.parse_args().encoder)
