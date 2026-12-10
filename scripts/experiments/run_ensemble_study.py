"""Screen ensembles on days 2–3, lock their specs, then confirm on day 4."""
import argparse
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from scripts.validation import ndcg_per_search
from .ensemble_sources import ANCHOR, CACHE, STUDY, Source, catalog, oof
from .report_feature_ablations import paired_interval
from .run_feature_ablations import KEYS, ROOT, SOURCE, cache_directory, write_parquet


SCORE_METHODS = ("rank", "rrf10", "rrf30", "rrf60", "zscore")
FAMILIES = ("b5", "b2", "b3", "b4", "b0", "text")


def save_json(path, value):
    body = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(body + "\n", encoding="utf8")
    temporary.replace(path)


def context(frame):
    return {
        "short": frame["query"].fillna("").str.split().str.len().le(2).to_numpy(),
        "history": frame.user_history_present.groupby(frame.search_id).transform("max").to_numpy(dtype=bool),
    }


def validation(day):
    path = cache_directory() / f"day_{day}/validation.parquet"
    frame = pd.read_parquet(path, columns=[*KEYS, "target", "pctr"])
    raw = pd.read_parquet(SOURCE, columns=[*KEYS, "query", "user_history_present"]).loc[frame.index]
    pd.testing.assert_frame_equal(frame[KEYS], raw[KEYS])
    frame = frame.join(raw[["query", "user_history_present"]])
    return frame.loc[frame.search_id.isin(frame.loc[frame.target.gt(0), "search_id"])]


class Fold:
    def __init__(self, frame):
        self.frame = frame.sort_values(["search_id", "item_id"])
        f = self.frame
        self.group, self.searches = pd.factorize(f.search_id, sort=False)
        self.sizes = np.bincount(self.group)
        self.starts = np.r_[0, np.cumsum(self.sizes[:-1])]
        self.positions = np.arange(len(f)) - self.starts[self.group]
        self.target = f.target.to_numpy(dtype=np.float32) if "target" in f else None
        self.context = context(f)
        self.normalized = {}
        self.query = f.search_id
        if self.target is not None:
            self.discount = 1/np.log2(np.arange(10)+2)
            self.weights = np.r_[self.discount, 0.][np.minimum(self.positions, 10)]
            self.ideal = np.add.reduceat(self.target[self.order(self.target)]*self.weights, self.starts)
            if (self.ideal <= 0).any():
                raise ValueError("Validation fold contains a zero-IDCG group")

    def order(self, score):
        return np.lexsort((-score, self.group))

    def metric(self, score):
        return np.add.reduceat(self.target[self.order(score)] * self.weights, self.starts) / self.ideal

    def signal(self, name, method):
        key = name, method
        if key in self.normalized:
            return self.normalized[key]
        raw = self.normalized[name, "raw"]
        if method == "zscore":
            mean = np.add.reduceat(raw, self.starts)/self.sizes
            centered = raw - mean[self.group]
            std = np.sqrt(np.add.reduceat(centered**2, self.starts)/self.sizes)
            values = np.clip(centered/np.maximum(std[self.group], 1e-7), -3, 3)
        else:
            rank = pd.Series(raw, index=self.frame.index).groupby(self.query, sort=False).rank()
            r = rank.to_numpy()
            values = r / self.sizes[self.group] if method == "rank" else 1/(int(method[3:])+self.sizes[self.group]+1-r)
        result = values.astype(np.float32)
        self.normalized[key] = result
        return result

    def load(self, sources, day):
        raw = validation(day)
        for name, source in sources.items():
            if source.family in {"b0", "text"}:
                score = oof(source, raw, day)
            else:
                # Artifacts are row-aligned with the full validation set.
                full = pd.read_parquet(cache_directory() / f"day_{day}/validation.parquet",
                                       columns=KEYS) if not hasattr(self, "_full") else self._full
                self._full = full
                score = pd.Series(oof(source, full, day), index=full.index).loc[raw.index].to_numpy()
            aligned = pd.Series(score, index=raw.index).loc[self.frame.index].to_numpy(np.float32)
            if not np.isfinite(aligned).all():
                raise ValueError(f"Non-finite scores for {name} on day {day}")
            self.normalized[name, "raw"] = aligned
        self.__dict__.pop("_full", None)


def blend(fold, spec):
    result = sum(float(weight)*fold.signal(name, spec["method"]) for name, weight in spec["weights"].items())
    if "gate" in spec:
        other = fold.signal(spec["extra"], spec["method"])
        weight = .15 * (fold.context[spec["gate"]] == spec["side"])
        result = (1-weight)*result + weight*other
    return result


def stack_matrix(fold, inputs):
    rank = [fold.signal(name, "rank") for name in inputs]
    return np.column_stack([*rank, *(fold.signal(name, "zscore") for name in inputs),
                            np.ptp(rank, axis=0), fold.context["short"], fold.context["history"]]).astype(np.float32)


def train_stack(folds, spec):
    from sklearn.linear_model import LogisticRegression, Ridge
    x = np.concatenate([stack_matrix(fold, spec["inputs"]) for fold in folds])
    target = np.concatenate([fold.target for fold in folds])
    if spec["kind"] == "ridge":
        gain = np.concatenate([fold.target / fold.ideal[fold.group] for fold in folds])
        return Ridge(alpha=spec["alpha"]).fit(x, gain)
    if spec["kind"] == "logistic":
        return LogisticRegression(C=spec["c"], max_iter=250).fit(x, target)
    from catboost import CatBoostRanker, Pool
    sizes = np.concatenate([fold.sizes for fold in folds])
    groups = np.repeat(np.arange(len(sizes)), sizes)
    model = CatBoostRanker(loss_function="QuerySoftMax", depth=spec["depth"], iterations=160,
                           learning_rate=.06, thread_count=6, random_seed=42,
                           verbose=False, allow_writing_files=False)
    return model.fit(Pool(x, target, group_id=groups))


def apply_stack(fold, spec, fitted):
    x = stack_matrix(fold, spec["inputs"])
    return (fitted.predict_proba(x) @ fitted.classes_ if spec["kind"] == "logistic" else fitted.predict(x))


def evaluate(spec, folds, fitted=None):
    scores = {day: (apply_stack(fold, spec, fitted) if fitted is not None else blend(fold, spec))
              for day, fold in folds.items()}
    metrics = {day: fold.metric(scores[day]) for day, fold in folds.items()}
    return metrics, scores


def rank_specs(rows, family=None):
    return sorted((r for r in rows if family is None or r["family"] == family),
                  key=lambda r: (-r["selection"], r["id"]))


def probe_expansion():
    sources = catalog()
    b4 = "b4/item_revisit_plus_e5"
    outcomes = {}
    for day in (2, 3):
        fold = Fold(validation(day))
        fold.load({n:sources[n] for n in (ANCHOR, b4)}, day)
        base = fold.signal(ANCHOR, "rank")
        baseline = fold.metric(base)
        outcomes[f"b4_day_{day}"] = {
            str(w): float((fold.metric((1-w)*base+w*fold.signal(b4, "rank"))-baseline).mean())
            for w in (.05, .15)
        }
    path = ROOT / "experiments/b6_reranking_pilots/oof/qwen_day_3.parquet"
    saved = pd.read_parquet(path).set_index(KEYS).score
    fold.normalized["qwen", "raw"] = saved.reindex(pd.MultiIndex.from_frame(fold.frame[KEYS])).to_numpy()
    if not np.isfinite(fold.normalized["qwen", "raw"]).all():
        raise ValueError("Qwen pilot keys do not match the day-3 active searches")
    for w in (.05, .15):
        delta = pd.Series(fold.metric((1-w)*base+w*fold.signal("qwen", "rank"))-baseline, index=fold.searches)
        lo, hi = paired_interval(delta, pd.Series(3, index=fold.searches))
        outcomes[f"qwen_day_3_weight_{w}"] = dict(delta=float(delta.mean()), low=float(lo), high=float(hi))
    outcomes["b4_bge"] = any(all(outcomes[f"b4_day_{d}"][str(w)] > 0 for d in (2, 3)) for w in (.05, .15))
    outcomes["qwen_full"] = any(outcomes[f"qwen_day_3_weight_{w}"]["low"] > 0 for w in (.05, .15))
    save_json(STUDY / "expansion_probes.json", outcomes)
    print(json.dumps(outcomes), flush=True)


def screen():
    if (STUDY / "locked_finalists.json").is_file():
        print("Using the existing locked finalists", flush=True)
        return
    catalogued = catalog()
    source_manifest = {name: asdict(s) for name, s in catalogued.items()}
    save_json(STUDY / "sources.json", source_manifest)
    folds = {day: Fold(validation(day)) for day in (2, 3)}
    for day, fold in folds.items():
        fold.load(catalogued, day)
        reference = pd.Series(fold.normalized[ANCHOR, "raw"], index=fold.frame.index)
        official = ndcg_per_search(fold.frame, reference)
        np.testing.assert_allclose(fold.metric(reference.to_numpy()), official.reindex(fold.searches), atol=1e-12)
    rows, probes, seen = [], [], set()
    bases = {day: fold.metric(fold.normalized[ANCHOR, "raw"]) for day, fold in folds.items()}
    print(f"Loaded {len(catalogued)} sources using days 2 and 3 only", flush=True)

    def run(spec, fitted=None):
        key = json.dumps(spec, sort_keys=True)
        if key in seen or len(seen) >= 800:
            return
        seen.add(key)
        days = {3: folds[3]} if fitted is not None else folds
        metrics, _ = evaluate(spec, days, fitted)
        row = dict(spec, id=hashlib.sha256(key.encode()).hexdigest()[:12],
                   selection=float(np.concatenate(list(metrics.values())).mean()),
                   **{f"day_{day}": float(values.mean()) for day, values in metrics.items()})
        rows.append(row)
        return row

    for name, source in catalogued.items():
        singles = {day: fold.metric(fold.normalized[name, "raw"]) for day, fold in folds.items()}
        pair = [run(dict(family="rank", method="rank", weights={ANCHOR: 1-w, name: w}))
                for w in (.05, .15) if name != ANCHOR]
        own = float(np.concatenate(list(singles.values())).mean())
        gain = max((r["selection"] for r in pair if r), default=own) - float(np.concatenate(list(bases.values())).mean())
        probes.append(dict(source=name, family=source.family, own_ndcg=own, blend_delta=gain))
    probe = pd.DataFrame(probes)
    probe.to_csv(STUDY / "source_screen.csv", index=False)
    keep = [ANCHOR]
    for fam in FAMILIES:
        pool = probe.loc[probe.family.eq(fam)]
        keep.extend(pool.nlargest(2, "blend_delta").source)
        keep.extend(pool.nlargest(1, "own_ndcg").source)
    keep = list(dict.fromkeys(keep))[:20]
    print(f"Selected {len(keep)} sources for weight search", flush=True)
    # Drop the larger inventory before the weight search.
    for fold in folds.values():
        fold.normalized = {key: value for key, value in fold.normalized.items() if key[0] in keep}
    rows[:] = [r for r in rows if set(r["weights"]) <= set(keep)]
    for method in SCORE_METHODS:
        family = "score" if method == "zscore" else "rank"
        for name in keep:
            if name != ANCHOR:
                for w in (.10, .20, .35, .50):
                    run(dict(family=family, method=method, weights={ANCHOR: 1-w, name: w}))
        b2 = next((name for name in keep if catalogued[name].family == "b2"), None)
        b3 = next((name for name in keep if catalogued[name].family == "b3"), None)
        if b2 and b3:
            run(dict(family=family, method=method, weights={ANCHOR:.50, b2:.30, b3:.20}))
            run(dict(family=family, method=method, weights=dict.fromkeys((ANCHOR, b2, b3), 1/3)))
        representatives = [next((name for name in keep if catalogued[name].family == fam), None)
                           for fam in FAMILIES]
        members = [name for name in representatives if name is not None]
        run(dict(family=family, method=method, weights=dict.fromkeys(members, 1/len(members))))
    b2_candidates = [name for name in keep if catalogued[name].family == "b2"]
    b3_candidates = [name for name in keep if catalogued[name].family == "b3"]
    for b2 in b2_candidates:
        for b3 in b3_candidates:
            for w in (.25, .50, .75):
                run(dict(family="score", method="raw", weights={b2:1-w, b3:w}))
    for _ in range(2):
        for family in ("rank", "score"):
            for parent in rank_specs(rows, family)[:3]:
                for name in keep:
                    if name in parent["weights"]:
                        continue
                    for w in (.05, .15):
                        if len(seen) >= 710:
                            break
                        weights = {n: round((1-w)*v, 8) for n, v in parent["weights"].items()} | {name:w}
                        run(dict(family=family, method=parent["method"], weights=weights))
    for parent in [rank_specs(rows, fam)[0] for fam in ("rank", "score")]:
        for name in keep[:12]:
            for gate in ("history", "short"):
                for side in (False, True):
                    if len(seen) < 791:
                        run(dict(family="gate", method=parent["method"], weights=parent["weights"],
                                 extra=name, gate=gate, side=side))
    inputs = list(dict.fromkeys([ANCHOR, *(n for r in rank_specs(rows, "rank")[:2] for n in r["weights"]),
                                *(n for n in keep if catalogued[n].family in {"b0","b3","b4","text"})]))[:12]
    for params in ([dict(kind="ridge", alpha=k) for k in (.1, 1, 10)]
                   + [dict(kind="logistic", c=.1), dict(kind="catboost", depth=3), dict(kind="catboost", depth=4)]):
        spec = dict(family="stack", inputs=inputs, **params)
        run(spec, train_stack([folds[2]], spec))
    save_json(STUDY / "screening.json", rows)
    shortlist = [r for fam in ("rank", "score", "gate", "stack") for r in rank_specs(rows, fam)[:2]]
    if len(shortlist) != 8:
        raise ValueError("Expected two candidates from each ensemble family")
    save_json(STUDY / "locked_finalists.json", shortlist)
    print(f"Locked {len(shortlist)} candidates after {len(rows)} shortlist comparisons", flush=True)


def model_inputs(spec):
    return set(spec.get("inputs", spec.get("weights", {}))) | ({spec["extra"]} if "extra" in spec else set())


def confirm():
    manifest = json.loads((STUDY / "sources.json").read_text())
    shortlist = json.loads((STUDY / "locked_finalists.json").read_text())
    names = set.union({ANCHOR}, *(model_inputs(s) for s in shortlist))
    sources = {name: Source(**manifest[name]) for name in sorted(names)}
    folds = {day: Fold(validation(day)) for day in (2, 3, 4)}
    for day, fold in folds.items():
        fold.load(sources, day)
    hold = folds[4]
    baseline = hold.metric(hold.normalized[ANCHOR, "raw"])
    contacts = np.maximum.reduceat(hold.target, hold.starts) == 3
    days = pd.Series(4, index=hold.searches)
    control_top = hold.order(hold.normalized[ANCHOR, "raw"])[hold.positions < 10]
    records = []
    for spec in shortlist:
        fitted = train_stack([folds[2], folds[3]], spec) if spec["family"] == "stack" else None
        metrics, scores = evaluate(spec, {4: hold}, fitted)
        score, metric = scores[4], metrics[4]
        delta = pd.Series(metric-baseline, index=hold.searches)
        lo, hi = paired_interval(delta, days)
        top = hold.order(score)[hold.positions < 10]
        destination = STUDY / "confirmation" / f"{spec['id']}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(hold.frame[KEYS].assign(score=score), destination)
        records.append(dict(spec, ndcg10=float(metric.mean()), delta=float(delta.mean()), ci95_low=float(lo),
                            ci95_high=float(hi), contact_delta=float(delta.loc[contacts].mean()),
                            shared_top10=float(np.isin(top, control_top).mean()),
                            top10_sha256=hashlib.sha256(top.tobytes()).hexdigest()))
    ordered = sorted(records, key=lambda r: (-r["ndcg10"], r["id"]))
    selected, families, hashes = [], set(), set()
    for option in ordered:
        if option["family"] not in families and option["top10_sha256"] not in hashes:
            selected.append(option)
            families.add(option["family"])
            hashes.add(option["top10_sha256"])
    if len(selected) < 3:
        raise ValueError("Fewer than three distinct ensemble families remain")
    save_json(STUDY / "confirmation.json", ordered)
    save_json(STUDY / "stepik_finalists.json", selected[:3])
    for name in ("b2", "b5"):
        pair = (f"{name}/ensemble_bge_add", f"{name}/ensemble_bge_seed2026")
        if all(n in manifest for n in pair):
            stable = []
            for day, fold in folds.items():
                f = pd.read_parquet(cache_directory() / f"day_{day}/validation.parquet", columns=KEYS)
                scores = [pd.Series(oof(Source(**manifest[n]), f, day), index=f.index)
                          .loc[fold.frame.index].to_numpy() for n in pair]
                first, second = [float(fold.metric(s).mean()) for s in scores]
                stable.append(dict(day=day, seed_42=first, seed_2026=second, delta=second-first))
            pd.DataFrame(stable).to_csv(STUDY / f"seed_replay_{name}.csv", index=False)
    print(pd.DataFrame(ordered)[["id", "family", "ndcg10", "delta", "contact_delta"]].to_string(index=False), flush=True)


def ablate():
    manifest = json.loads((STUDY / "sources.json").read_text())
    specs = json.loads((STUDY / "stepik_finalists.json").read_text())
    names = set.union(set(), *(model_inputs(s) for s in specs))
    sources = {n: Source(**manifest[n]) for n in sorted(names)}
    folds = {day: Fold(validation(day)) for day in (2, 3, 4)}
    for day, fold in folds.items():
        fold.load(sources, day)
    result = []
    for spec in specs:
        for family in sorted({sources[n].family for n in model_inputs(spec)}):
            removed = {n for n in model_inputs(spec) if sources[n].family == family}
            candidate = spec.copy()
            if spec["family"] == "stack":
                candidate["inputs"] = [n for n in spec["inputs"] if n not in removed]
                if not candidate["inputs"]:
                    continue
                fit = train_stack([folds[2], folds[3]], candidate)
                score = apply_stack(folds[4], candidate, fit)
            else:
                weights = {n: w for n, w in spec["weights"].items() if n not in removed}
                if not weights:
                    continue
                candidate["weights"] = {n: w/sum(weights.values()) for n, w in weights.items()}
                if spec.get("extra") in removed:
                    candidate.pop("gate")
                score = blend(folds[4], candidate)
            ndcg = float(folds[4].metric(score).mean())
            result.append(dict(id=spec["id"], family=family, ndcg10=ndcg, delta=ndcg-spec["ndcg10"]))
    pd.DataFrame(result).to_csv(STUDY / "finalist_ablations_day4.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["probe", "screen", "confirm", "ablate"])
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == "probe":
        probe_expansion()
    elif args.stage == "screen":
        screen()
    elif args.stage == "confirm":
        confirm()
    else:
        ablate()
