"""Cache FP32 cosine similarities computed with frozen multilingual E5-base."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .prepare_neural_features import BATCH_SIZE, MAX_LENGTH, e5_scores, neural_cache
from .run_feature_ablations import KEYS, ROOT, SOURCE, write_parquet


STUDY = ROOT / "experiments/e5_base_ablations"
MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
FEATURE = "e5_base"


def cache_path():
    signature = hashlib.sha256(Path(__file__).read_bytes() + neural_cache().name.encode()).hexdigest()[:16]
    return STUDY / "cache" / signature / f"{FEATURE}.parquet"


def main():
    path = cache_path()
    if path.is_file() and path.with_suffix(".json").is_file():
        print(f"Using {path}", flush=True)
        return

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    from .benchmark_text_encoders import FILES

    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for E5-base")
    weights = snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = AutoModel.from_pretrained(weights, dtype=torch.float16, use_safetensors=True,
                                      local_files_only=True).eval().to("cuda")
    data = pd.read_parquet(SOURCE, columns=[*KEYS, "query", "title", "query_available", "title_available"])
    available = data.query_available & data.title_available
    text = data.loc[available, ["query", "title"]].apply(
        lambda column: column.str.replace("[скрыто]", " ", regex=False).str.strip(),
    )
    start = perf_counter()
    scores = pd.Series(e5_scores(model, tokenizer, text), index=text.index, dtype="float32")
    result = data[KEYS].assign(**{FEATURE: scores})
    mask = available.to_numpy(dtype=bool)
    if (not np.array_equal(result[FEATURE].notna().to_numpy(), mask)
            or not np.isfinite(result[FEATURE].to_numpy()[mask]).all()):
        raise ValueError("E5-base coverage or scores fail validation")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(result, path)
    metadata = dict(repo=MODEL, revision=REVISION, rows=len(result), scored=int(mask.sum()),
                    dimensions=model.config.hidden_size, batch_size=BATCH_SIZE, max_length=MAX_LENGTH,
                    device=torch.cuda.get_device_name(), inference_dtype="float16", feature_dtype="float32",
                    runtime_seconds=round(perf_counter()-start, 1))
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
