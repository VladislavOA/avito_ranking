"""Run three controlled neural and CatBoost reranking pilots on validation day 3."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.validation import ndcg_per_search
from .prepare_neural_features import neural_cache
from .report_b5_ensemble_value import compare_top10, positions
from .report_feature_ablations import paired_interval
from .run_b4_feature_ablations import write_configuration
from .run_b5_feature_ablations import RANKER_PARAMS, fit_ranker_model
from .run_b5_tuning import select_features
from .run_e5_base_ablations import load_features
from .run_feature_ablations import KEYS, ROOT, SOURCE, cache_directory, write_parquet
from .run_neural_feature_ablations import aligned_scores


STUDY = ROOT / "experiments/b6_reranking_pilots"
CACHE = STUDY / "cache"
DAY = 3
SEED = 42
TEXT_COLUMNS = ["query", "title"]
FLAGS = ["query_available", "title_available"]
TREE_ITERATIONS = 500
YETI = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"
TEXT_MODELS = {
    "bge": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "qwen": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
}
TEXT_SETTINGS = {"minilm_tuned": (128, 96), "bge": (96, 96), "qwen": (64, 144)}
MODELS = ("querysoftmax_cpu", "yetirank", *TEXT_SETTINGS)
TEXT_BLEND_WEIGHT = .15
QWEN_INSTRUCTION = "Given a marketplace search query, retrieve listings whose titles match the buyer's intent."


def save_scores(name, validation, scores, **metadata):
    if len(validation) != len(scores) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores from {name}")
    path = STUDY / "oof" / f"{name}_day_{DAY}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(validation[KEYS].assign(score=scores).reset_index(drop=True), path)
    (STUDY / f"{name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")


def completed(name):
    return ((STUDY / f"{name}.json").is_file()
            and (STUDY / "oof" / f"{name}_day_{DAY}.parquet").is_file())


def fold_frames():
    return pd.read_parquet(cache_directory() / f"day_{DAY}/validation.parquet", columns=[*KEYS, "target", "pctr"])


def active_queries(frame):
    return frame.loc[frame.target.gt(0), "search_id"].unique()


def evaluated_rows(frame):
    return frame.search_id.isin(active_queries(frame))


def run_tree(name):
    selected = select_features()
    train, valid, columns = load_features(selected["recipe"], selected["encoders"], DAY)
    train = train.loc[evaluated_rows(train)]
    objective = YETI if name == "yetirank" else "QuerySoftMax"
    params = RANKER_PARAMS | dict(task_type="CPU", iterations=TREE_ITERATIONS, loss_function=objective,
                                  one_hot_max_size=10, max_ctr_complexity=1, border_count=128,
                                  verbose=100)
    start = perf_counter()
    model, pool = fit_ranker_model(train, valid, columns, params)
    scores = model.predict(pool, thread_count=params["thread_count"])
    save_scores(name, valid, scores, params=params, features=selected, train_rows=len(train),
                train_queries=int(train.search_id.nunique()), seconds=perf_counter()-start)
    print(f"{name}: {perf_counter()-start:.1f}s", flush=True)


def text_source(days, labels=False):
    cols = [*KEYS, *TEXT_COLUMNS, *FLAGS]
    if labels:
        cols.extend(["target", "pctr"])
    data = pd.read_parquet(SOURCE, columns=cols, filters=[("day", "in", list(days))])
    return data.loc[data.query_available & data.title_available].drop(columns=FLAGS)


def clean_text(frame):
    return frame.assign(**{
        col: frame[col].str.replace("[\u0441\u043a\u0440\u044b\u0442\u043e]", " ", regex=False).str.strip()
        for col in TEXT_COLUMNS
    })


def make_training_sample(train):
    pos = train.loc[train.target.gt(0)]
    neg = train.loc[train.target.eq(0) & train.search_id.isin(pos.search_id)]
    hard = neg.sort_values(["pctr", "item_id"], ascending=[False, True]).groupby("search_id").head(2)
    other = neg.drop(index=hard.index).sample(frac=1, random_state=SEED).groupby("search_id").head(2)
    return clean_text(pd.concat([pos, hard, other]).sample(frac=1, random_state=SEED))


def train_minilm(weights, tokenizer, training_pool=None, checkpoint=None):
    import torch
    from transformers import AutoModelForSequenceClassification

    start = perf_counter()
    torch.manual_seed(SEED)
    if training_pool is None:
        training_pool = text_source((0, 1), labels=True)
    if checkpoint is None:
        checkpoint = CACHE / "minilm_tuned"
    train = make_training_sample(training_pool)
    model = AutoModelForSequenceClassification.from_pretrained(
        weights, num_labels=3, ignore_mismatched_sizes=True, local_files_only=True, use_safetensors=True,
    )
    backbone = model.base_model
    backbone.embeddings.requires_grad_(False)
    for layer in backbone.encoder.layer[:-4]:
        layer.requires_grad_(False)
    model = model.to("cuda").train()
    optimizer = torch.optim.AdamW([
        {"params": [param for param in backbone.parameters() if param.requires_grad], "lr": 2e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},
    ])
    fields = [train[col].tolist() for col in TEXT_COLUMNS]
    labels = train.target.map({0: 0, 1: 1, 3: 2}).to_numpy(dtype=np.int64, copy=True)
    batch_size = 64
    steps = (len(train)+batch_size-1)//batch_size
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    sum_loss = 0.
    for step, first in enumerate(range(0, len(train), batch_size), 1):
        end = first+batch_size
        batch = tokenizer(*(field[first:end] for field in fields), padding=True, truncation=True,
                          max_length=96, pad_to_multiple_of=8, return_tensors="pt").to("cuda")
        expected = torch.as_tensor(labels[first:end], device="cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            loss = model(**batch, labels=expected).loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        sum_loss += loss.detach().item()
        if step % 200 == 0 or step == steps:
            print(f"MiniLM {step}/{steps} loss={sum_loss/step:.4f} seconds={perf_counter()-start:.1f}", flush=True)
    if not np.isfinite(sum_loss):
        raise ValueError("MiniLM fine-tuning loss is not finite")
    model.eval().half().save_pretrained(checkpoint)
    metadata = dict(train_rows=len(train), train_counts={str(k): int(v) for k, v in train.target.value_counts().items()},
                    train_queries=int(train.search_id.nunique()), train_seconds=perf_counter()-start,
                    train_days=sorted(map(int, train.day.unique())), epochs=1, seed=SEED, batch_size=batch_size,
                    backbone_lr=2e-5, classifier_lr=1e-4, unfrozen_layers=4, dtype=str(dtype),
                    negatives_per_query={"high_pctr": 2, "random": 2})
    checkpoint.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    return model, metadata


def qwen_batch(tokenizer, queries, titles, max_length):
    prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
              "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    start_ids = tokenizer.encode(prefix, add_special_tokens=False)
    end_ids = tokenizer.encode(suffix, add_special_tokens=False)
    messages = [f"<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {query}\n<Document>: {title}"
                for query, title in zip(queries, titles, strict=True)]
    ids = tokenizer(messages, add_special_tokens=False, truncation=True,
                    max_length=max_length-len(start_ids)-len(end_ids))["input_ids"]
    return tokenizer.pad({"input_ids": [start_ids + values + end_ids for values in ids]}, padding=True,
                         pad_to_multiple_of=8, return_attention_mask=True, return_tensors="pt")


def score_pairs(model, tokenizer, pairs, name, batch_size=None):
    import torch

    size, length = TEXT_SETTINGS[name]
    if batch_size is not None:
        size = batch_size
    scores = []
    fields = [pairs[col].tolist() for col in TEXT_COLUMNS]
    with torch.inference_mode():
        for first in range(0, len(pairs), size):
            fields_batch = [values[first:first+size] for values in fields]
            if name == "qwen":
                batch = qwen_batch(tokenizer, *fields_batch, length)
                pred = model(**batch.to("cuda"), use_cache=False, logits_to_keep=1).logits[:, -1].float()
                yes = tokenizer.convert_tokens_to_ids("yes")
                no = tokenizer.convert_tokens_to_ids("no")
                score = pred[:, yes] - pred[:, no]
            else:
                batch = tokenizer(*fields_batch, padding=True, truncation=True, max_length=length,
                                  pad_to_multiple_of=8, return_tensors="pt").to("cuda")
                logits = model(**batch).logits.float()
                if name == "minilm_tuned":
                    probs = logits.softmax(dim=-1)
                    score = probs[:, 1] + 3*probs[:, 2]
                else:
                    score = logits[:, 0]
            scores.append(score.cpu().numpy())
    return np.concatenate(scores)


def run_text(name):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    from .benchmark_text_encoders import FILES, MODELS as ENCODERS

    if name == "minilm_tuned":
        repo, revision = ENCODERS["minilm"]
        weights = snapshot_download(repo, revision=revision, allow_patterns=FILES)
    else:
        repo, revision = TEXT_MODELS[name]
        weights = snapshot_download(
            repo, revision=revision, local_dir=CACHE / "weights" / name,
            allow_patterns=[*FILES, "tokenizer.model", "vocab.json", "merges.txt", "*.jinja"],
        )
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True,
                                             padding_side="left" if name == "qwen" else "right")
    training = {}
    if name == "minilm_tuned" and not (CACHE / "minilm_tuned.json").is_file():
        model, training = train_minilm(weights, tokenizer)
    else:
        loader = AutoModelForCausalLM if name == "qwen" else AutoModelForSequenceClassification
        if name == "minilm_tuned":
            weights = CACHE / "minilm_tuned"
            training = json.loads((CACHE / "minilm_tuned.json").read_text(encoding="utf8"))
        model = loader.from_pretrained(weights, dtype=torch.float16, use_safetensors=True,
                                       local_files_only=True).to("cuda").eval()
    all_rows = fold_frames()
    valid = all_rows.loc[evaluated_rows(all_rows)]
    paired = valid[KEYS].merge(clean_text(text_source((DAY,))), on=KEYS, how="left",
                              validate="one_to_one", sort=False)
    pairs = paired[TEXT_COLUMNS].dropna().drop_duplicates().reset_index(drop=True)
    # Measure warmed inference, including tokenization, on the same distinct pairs for all models.
    workload = pairs.sample(10000, random_state=SEED)
    score_pairs(model, tokenizer, workload.iloc[:256], name)
    start = perf_counter()
    bench = score_pairs(model, tokenizer, workload, name)
    elapsed = perf_counter()-start
    if not np.isfinite(bench).all():
        raise ValueError(f"Invalid benchmark scores from {name}")
    print(f"{name}: 10,000 pairs in {elapsed:.2f}s. Scoring {len(pairs):,} distinct pairs.", flush=True)
    start = perf_counter()
    scores = score_pairs(model, tokenizer, pairs, name)
    ranks = paired.merge(pairs.assign(score=scores), on=TEXT_COLUMNS, how="left", validate="many_to_one").score
    missing = int(ranks.isna().sum())
    ranks = ranks.fillna(float(scores.min())-1).to_numpy()
    save_scores(name, valid, ranks, repo=repo, revision=revision, training=training,
                benchmark_pairs=len(bench), benchmark_seconds=elapsed, distinct_pairs=len(pairs),
                score_seconds=perf_counter()-start, missing_text_rows=missing, device=torch.cuda.get_device_name(),
                inference_dtype="float16", batch_size=TEXT_SETTINGS[name][0], max_length=TEXT_SETTINGS[name][1],
                instruction=QWEN_INSTRUCTION if name == "qwen" else None)


def report():
    all_rows = fold_frames()
    active = evaluated_rows(all_rows)
    valid = all_rows.loc[active]
    selected = select_features()
    base = aligned_scores(all_rows, ROOT / selected["reference"] / f"oof_day_{DAY}.parquet").score.loc[active]
    frozen = pd.read_parquet(neural_cache() / "minilm.parquet").loc[valid.index]
    pd.testing.assert_frame_equal(frozen[KEYS], valid[KEYS])
    minilm = frozen.minilm.fillna(frozen.minilm.min()-1)
    outputs = {"b5_gpu": base, "pctr": valid.pctr, "minilm_frozen": minilm}
    for name in MODELS:
        path = STUDY / "oof" / f"{name}_day_{DAY}.parquet"
        if completed(name):
            frame = all_rows if name in ("querysoftmax_cpu", "yetirank") else valid
            outputs[name] = aligned_scores(frame, path).score.loc[valid.index]
    b5_rank = base.groupby(valid.search_id).rank(pct=True)
    for name in ("minilm_frozen", *TEXT_SETTINGS):
        if name in outputs:
            rank = outputs[name].groupby(valid.search_id).rank(pct=True)
            outputs[f"b5_85_{name}_15"] = (1-TEXT_BLEND_WEIGHT)*b5_rank + TEXT_BLEND_WEIGHT*rank
    scores = {name: ndcg_per_search(valid, score) for name, score in outputs.items()}
    days = valid.groupby("search_id").day.first()
    contacts = valid.groupby("search_id").target.max().eq(3)
    b5_positions = positions(valid, base)
    rows = []
    for name, values in scores.items():
        counterpart = "querysoftmax_cpu" if name == "yetirank" and "querysoftmax_cpu" in scores else "b5_gpu"
        if name in TEXT_SETTINGS:
            counterpart = "minilm_frozen"
        elif name.startswith("b5_85_") and name != "b5_85_minilm_frozen_15":
            counterpart = "b5_85_minilm_frozen_15"
        delta = values - scores[counterpart]
        lo, hi = paired_interval(delta, days)
        b5_delta = values-scores["b5_gpu"]
        lo_b5, hi_b5 = paired_interval(b5_delta, days)
        diversity = compare_top10(valid, b5_positions, positions(valid, outputs[name]), -b5_delta)
        rows.append(dict(model=name, active_searches=len(values), contact_searches=int(contacts.sum()),
                         ndcg10=values.mean(), contact_ndcg10=values.loc[contacts].mean(),
                         reference=counterpart, delta=delta.mean(), ci95_low=lo, ci95_high=hi,
                         delta_vs_b5=b5_delta.mean(), b5_ci95_low=lo_b5, b5_ci95_high=hi_b5,
                         top10_overlap=diversity["shared_slots"]/diversity["slots"], **diversity))
    report = pd.DataFrame(rows)
    report.to_csv(STUDY / "metrics_day_3.csv", index=False)
    print(report[["model", "ndcg10", "contact_ndcg10", "delta", "delta_vs_b5", "top10_overlap"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*MODELS, "report"])
    name = parser.parse_args().stage
    CACHE.mkdir(parents=True, exist_ok=True)
    write_configuration(STUDY / "config.json", dict(day=DAY, seed=SEED, selected_b5=select_features(),
                        tree_iterations=TREE_ITERATIONS, yeti=YETI, text_models=TEXT_MODELS,
                        text_inference=TEXT_SETTINGS, text_blend_weight=TEXT_BLEND_WEIGHT))
    if name == "report":
        report()
    elif not completed(name):
        if name in TEXT_SETTINGS:
            run_text(name)
        else:
            run_tree(name)
