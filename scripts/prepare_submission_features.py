"""Cache the test MiniLM scores using the validated encoder recipe."""
import hashlib

import numpy as np
import pandas as pd

from .experiments.prepare_neural_features import neural_cache
from .experiments.run_feature_ablations import KEYS, ROOT, write_parquet


TEST = ROOT / "data/processed/test.parquet"


def test_minilm_path():
    stat = TEST.stat()
    signature = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    return neural_cache() / f"test_minilm_{signature}.parquet"


def prepare_test_minilm():
    path = test_minilm_path()
    if path.exists():
        print(f"Using {path}", flush=True)
        return

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .experiments.benchmark_text_encoders import FILES, MODELS
    from .experiments.prepare_neural_features import minilm_scores

    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for MiniLM test inference")
    repo, revision = MODELS["minilm"]
    weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
    candidates = pd.read_parquet(TEST, columns=[*KEYS, "query", "title", "query_available", "title_available"])
    eligible = candidates.query_available & candidates.title_available
    text = candidates.loc[eligible, ["query", "title"]].apply(
        lambda column: column.str.replace("[скрыто]", " ", regex=False).str.strip(),
    )
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        weights, dtype=torch.float16, use_safetensors=True, local_files_only=True,
    ).eval().to("cuda")
    scores = pd.Series(minilm_scores(model, tokenizer, text), index=text.index, dtype="float32")
    result = candidates[KEYS].assign(minilm=scores)
    if not np.array_equal(result.minilm.notna().to_numpy(), eligible.to_numpy(dtype=bool)):
        raise ValueError("MiniLM test coverage differs from available-text flags")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(result, path)
    print(f"Cached MiniLM scores for {len(scores):,} test rows", flush=True)


if __name__ == "__main__":
    prepare_test_minilm()
