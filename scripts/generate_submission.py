"""Generate a checked CSV and Stepik payload in a named submission directory."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .pack_submission import CANDIDATE_KEY, align_predictions, pack_submission


ROOT = Path(__file__).resolve().parents[1]
B2_RECIPE = "all_groups_tfidf"
KEY_TYPES = dict.fromkeys(CANDIDATE_KEY, "string[pyarrow]")


def predict_b2(device, encoder=None):
    from .experiments.run_feature_ablations import CAT_PARAMS, classifier_scores
    from .features import add_similarity, features

    study = ROOT / "experiments/feature_ablations"
    config = json.loads((study / "b2_multiclass/config.json").read_text(encoding="utf8"))
    if config["params"] != CAT_PARAMS:
        raise ValueError("B2 parameters differ from the validated configuration")
    blocks = [block for block in config["recipes"][B2_RECIPE] if block != "tfidf"]
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    print("Building features for full train and test", flush=True)
    x, v = features(train, blocks), features(test, blocks)
    add_similarity(train, test, x, v)
    x, v = x.astype("float32"), v.astype("float32")
    neural_metadata = {}
    if encoder:
        from .experiments.prepare_neural_features import STUDY, neural_cache
        from .experiments.run_feature_ablations import KEYS
        from .prepare_submission_features import test_minilm_path

        neural_config = json.loads((STUDY / "b2_multiclass/config.json").read_text(encoding="utf8"))
        cache = neural_cache()
        if (neural_config["original"] != config or neural_config["baseline_recipe"] != B2_RECIPE
                or neural_config["neural_cache"] != cache.name or encoder not in neural_config["variants"]):
            raise ValueError("MiniLM features differ from the validated recipe")
        for data, matrix, path in [(train, x, cache / "minilm.parquet"), (test, v, test_minilm_path())]:
            scored = pd.read_parquet(path)
            pd.testing.assert_frame_equal(data[KEYS], scored[KEYS])
            matrix[encoder] = scored[encoder]
        del data, scored
        neural_metadata = json.loads((cache / "minilm.json").read_text(encoding="utf8"))
    training_days = sorted(train.day.unique().tolist())
    columns = x.columns.tolist()
    x["target"] = train.target
    keys = test[CANDIDATE_KEY]
    del train, test
    print(f"Training B2 on {len(x):,} rows ({device})", flush=True)
    predictions = classifier_scores("b2_multiclass", x, v, columns, device)
    summary = pd.read_csv(study / "metrics_summary.csv")
    cv = summary.loc[summary.model.eq("b2_multiclass") & summary.recipe.eq(B2_RECIPE)].iloc[0]
    metadata = dict(model="b2_multiclass", recipe=B2_RECIPE, blocks=config["recipes"][B2_RECIPE],
                    params=CAT_PARAMS, objective="MultiClass", device=device, training_days=training_days,
                    cv_ndcg10=float(cv.oof_ndcg10), versions=config["versions"], columns=columns)
    if encoder:
        row = pd.read_csv(STUDY / "metrics_summary.csv")
        row = row.loc[row.model.eq("b2_multiclass") & row.encoder.eq(encoder)
                      & row.baseline_recipe.eq(B2_RECIPE)].iloc[0]
        metadata.update(recipe=f"{B2_RECIPE}_plus_{encoder}", blocks=[*metadata["blocks"], encoder],
                        encoder={key: neural_metadata[key] for key in ("repo", "revision", "batch_size",
                                                                         "max_length", "inference_dtype")},
                        cv_ndcg10=float(row.ndcg10))
    return keys.assign(score=predictions["score"]), metadata


def save_submission(name, predictions, metadata):
    raw = ROOT / "data/raw"
    template = pd.read_csv(raw / "sample_submission.csv", usecols=CANDIDATE_KEY,
                           dtype=KEY_TYPES, keep_default_na=False)
    candidates = pd.read_csv(raw / "test.csv.gz", usecols=CANDIDATE_KEY,
                             dtype=KEY_TYPES, keep_default_na=False)
    root = ROOT / "submissions"
    destination = root / name
    with TemporaryDirectory(dir=root, prefix=".building-") as directory:
        pending = Path(directory) / name
        pending.mkdir()
        csv = pending / "submission.csv"
        align_predictions(template, predictions).to_csv(csv, index=False)
        written = pd.read_csv(csv, dtype=KEY_TYPES, keep_default_na=False, float_precision="round_trip")
        checked = align_predictions(candidates, written)
        np.testing.assert_array_equal(checked.score, align_predictions(candidates, predictions).score)
        payload = pack_submission(checked)
        (pending / "submission-top10.txt").write_bytes(payload.encode("ascii"))
        metadata.update(rows=len(checked), searches=int(checked.search_id.nunique()),
                        packed_sha256=hashlib.sha256(payload.encode("ascii")).hexdigest())
        (pending / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        pending.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", choices=["b2_all_groups_tfidf", "b2_all_groups_tfidf_minilm"])
    source.add_argument("--scores", type=Path, help="CSV or Parquet with search_id,item_id,score")
    parser.add_argument("--name", required=True, help="New directory name under submissions/")
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.name):
        parser.error("--name must contain lowercase letters, digits, underscores or hyphens")
    root = ROOT / "submissions"
    root.mkdir(exist_ok=True)
    if (root / args.name).exists():
        parser.error(f"submissions/{args.name} already exists")
    if args.model:
        encoder = "minilm" if args.model == "b2_all_groups_tfidf_minilm" else None
        if encoder:
            from .prepare_submission_features import test_minilm_path

            if not test_minilm_path().exists():
                subprocess.run([sys.executable, "-m", "scripts.prepare_submission_features"], cwd=ROOT, check=True)
        predictions, metadata = predict_b2(args.device, encoder)
    else:
        predictions = (pd.read_parquet(args.scores) if args.scores.suffix.lower() == ".parquet"
                       else pd.read_csv(args.scores, dtype=KEY_TYPES, keep_default_na=False,
                                        float_precision="round_trip"))
        metadata = {"source_scores": str(args.scores)}
    print(save_submission(args.name, predictions, metadata))


if __name__ == "__main__":
    main()
