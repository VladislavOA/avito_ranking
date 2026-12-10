"""Train and package the fixed Stepik winner from the competition CSV files."""
import argparse
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from .experiments.ensemble_sources import Source, feature_path, predict
from .experiments.prepare_reranker_features import minilm_paths
from .experiments.run_e5_base_ablations import load_features
from .experiments.run_ensemble_study import apply_stack, train_stack
from .experiments.run_feature_ablations import DAYS, KEYS, ROOT, SOURCE, cache_directory, write_parquet
from .experiments.run_neural_feature_ablations import detach_feature
from .experiments.submit_ensemble_study import (
    load_oof_folds, load_test_fold, prediction_path, prepare_tabular, refit_source,
)
from .generate_submission import save_submission
from .prepare_submission_features import TEST


WINNER = ROOT / "submissions/ensemble-1-stack-1a2741f170a9/metadata.json"
MODULE = "scripts.reproduce_submission"


def winner():
    config = json.loads(WINNER.read_text(encoding="utf8"))
    return config["ensemble"], {name: Source(**s) for name, s in config["sources"].items()}


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, check=True)


def prepare_inputs():
    if not SOURCE.is_file() or not TEST.is_file():
        run("scripts.prepare_parquet")
    if not (cache_directory() / "columns.json").is_file():
        run("scripts.experiments.run_feature_ablations", "prepare")
    for encoder in ("minilm", "e5"):
        if not feature_path(encoder, DAYS[0], True).is_file():
            run("scripts.experiments.prepare_neural_features", encoder)
    if not feature_path("bge", DAYS[0], True).is_file():
        run("scripts.experiments.prepare_reranker_features", "bge")
    for day in DAYS:
        if not minilm_paths(day)[1].is_file():
            run("scripts.experiments.prepare_reranker_features", "minilm_tuned", "--day", day)


def fit_oof(source, day):
    path = source.path(day)
    if path.is_file():
        return
    encoders = [name for name in source.encoders if name != "bge"]
    train, valid, columns = load_features(source.recipe, encoders, day)
    if "bge" in source.encoders:
        bge = pd.read_parquet(feature_path("bge", day, True))
        train, valid = [detach_feature(frame, bge, "bge") for frame in (train, valid)]
        columns.append("bge")
    result = predict(source, train, valid, columns)
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError(f"Invalid OOF scores for {source.name} on day {day}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(valid[KEYS].assign(**result).reset_index(drop=True), path)
    print(f"Ready OOF predictions for {source.name} on day {day}", flush=True)


def reproduce(name):
    spec, sources = winner()
    prepare_inputs()
    for source in sources.values():
        if source.recipe:
            for day in DAYS:
                if not source.path(day).is_file():
                    run(MODULE, "_oof", source.name, day)
    prepare_tabular(sources)
    for source_name in sources:
        if not prediction_path(source_name).is_file():
            run(MODULE, "_refit", source_name)
    folds = load_oof_folds(sources)
    meta = train_stack(list(folds.values()), spec)
    test = load_test_fold(sources)
    scores = test.frame[KEYS[:2]].assign(score=apply_stack(test, spec, meta))
    return save_submission(name, scores, dict(ensemble=spec, train_days=[0, 1, 2, 3, 4],
                           sources={key: vars(source) for key, source in sources.items()}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_oof"]:
        fit_oof(winner()[1][sys.argv[2]], int(sys.argv[3]))
    elif sys.argv[1:2] == ["_refit"]:
        refit_source(winner()[1][sys.argv[2]])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--name", default="ensemble-1-reproduced", help="New folder under submissions")
        args = parser.parse_args()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.name):
            parser.error("--name must contain lowercase letters, digits, underscores or hyphens")
        if (ROOT / "submissions" / args.name).exists():
            parser.error(f"submissions/{args.name} already exists")
        print(reproduce(args.name))
