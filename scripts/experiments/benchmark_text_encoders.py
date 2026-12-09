"""Benchmark frozen text encoders on local Avito rows with CUDA FP16 inference."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "e5": ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    "minilm": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825"),
}
FILES = ["config.json", "model.safetensors", "sentencepiece.bpe.model", "*tokenizer*.json",
         "special_tokens_map.json"]


def inputs(size, seed):
    data = pd.read_parquet(ROOT / "data/processed/train.parquet",
                           columns=["query", "title", "query_available", "title_available"])
    pairs = data.loc[data.query_available & data.title_available, ["query", "title"]].drop_duplicates()
    n_queries = round(size * .02)
    queries = pairs["query"].drop_duplicates().sample(n_queries, random_state=seed)
    titles = pairs["title"].drop_duplicates().sample(size - n_queries, random_state=seed)
    texts = ["query: " + text for text in queries] + ["passage: " + text for text in titles]
    np.random.default_rng(seed).shuffle(texts)
    sampled_pairs = pairs.sample(size, random_state=seed)
    return {"e5": (texts,), "minilm": (sampled_pairs["query"].tolist(), sampled_pairs["title"].tolist())}


@torch.inference_mode()
def inference(model, encoded, is_encoder):
    batch = {key: value.to("cuda") for key, value in encoded.items()}
    prediction = model(**batch)
    if is_encoder:
        hidden = prediction.last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return torch.nn.functional.normalize(pooled, dim=1).cpu()
    return prediction.logits.float().cpu()


def benchmark(name, texts, batch_size, max_length, repeats):
    repo, revision = MODELS[name]
    is_encoder = name == "e5"
    start = perf_counter()
    path = snapshot_download(repo, revision=revision, allow_patterns=FILES)
    download_seconds = perf_counter() - start
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    loader = AutoModel if is_encoder else AutoModelForSequenceClassification
    model = loader.from_pretrained(path, dtype=torch.float16, use_safetensors=True,
                                   local_files_only=True).eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    size = len(texts[0])

    def tokenize():
        return [tokenizer(*(values[index:index+batch_size] for values in texts),
                          padding=True, truncation=True, max_length=max_length,
                          pad_to_multiple_of=8, return_tensors="pt")
                for index in range(0, size, batch_size)]

    initial = tokenize()
    for batch in initial[:4]:
        inference(model, batch, is_encoder)
    torch.cuda.synchronize()
    token_lengths = torch.cat([batch["attention_mask"].sum(dim=1) for batch in initial]).numpy()
    rows = []
    for _ in range(repeats):
        start = perf_counter()
        encoded = tokenize()
        tokenize_seconds = perf_counter() - start
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        outputs = [inference(model, batch, is_encoder) for batch in encoded]
        torch.cuda.synchronize()
        inference_seconds = perf_counter() - start
        if sum(len(out) for out in outputs) != size or not all(torch.isfinite(out).all() for out in outputs):
            raise ValueError(f"Invalid outputs from {repo}")
        rows.append(dict(tokenize_seconds=tokenize_seconds, inference_seconds=inference_seconds,
                         total_seconds=tokenize_seconds+inference_seconds,
                         peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20))
    result = dict(model=repo, revision=revision, inputs=size, batch_size=batch_size, max_length=max_length,
                  download_or_cache_seconds=download_seconds, load_seconds=load_seconds,
                  tokens_p50=float(np.median(token_lengths)), tokens_p95=float(np.quantile(token_lengths, .95)),
                  runs=rows, median={key: median(row[key] for row in rows) for key in rows[0]})
    result["inputs_per_second"] = size / result["median"]["total_seconds"]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--max-length", default=96, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 1 or args.max_length < 8 or args.max_length % 8:
        parser.error("Batch size and repeats must be positive, max length a positive multiple of 8")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark")
    size, seed = 10000, 42
    workloads = inputs(size, seed)
    data = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                transformers=transformers.__version__, cuda=torch.version.cuda, precision="fp16",
                dataset="train.parquet", seed=seed, results={})
    directory = ROOT / "experiments" / "text_encoder_speed"
    directory.mkdir(parents=True, exist_ok=True)
    for name, samples in workloads.items():
        print(f"Benchmarking {name} on {size} inputs using {data['device']}", flush=True)
        result = benchmark(name, samples, args.batch_size, args.max_length, args.repeats)
        print(json.dumps(result, indent=2), flush=True)
        data["results"][name] = result
        file = directory / f"benchmark_bs{args.batch_size}_len{args.max_length}.json"
        file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
