"""Controlled text ablations on the same folds and parameters as the pctr baselines."""
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.features import features
from .run_pctr_baselines import PARAMS, ROOT, rank_matrices, top_ten
from scripts.validation import cross_validate


def main():
    out = ROOT / 'experiments/text_ablations'
    out.mkdir(parents=True, exist_ok=True)
    previous = ROOT / 'experiments/pctr_baselines'
    baseline = pd.read_csv(previous / 'metrics.csv').pivot(index='day', columns='model', values='ndcg10')
    raw = pd.read_parquet(previous / 'raw_pctr.parquet')
    raw_order = top_ten(raw)
    keys = ['search_id', 'item_id', 'day']
    d = pd.read_parquet(ROOT / 'data/processed/train.parquet',
                        columns=keys + ['target','pctr','query','title','query_available','title_available'])
    groups = {'rank_lexical': ['lexical'], 'rank_numbers': ['numbers_models'],
              'rank_text': ['lexical','numbers_models']}
    # These features use only the individual query/title pair. No vocabulary is fitted.
    matrix = features(d, groups['rank_text'])
    columns = {name: features(d.head(1), blocks).columns.tolist() for name, blocks in groups.items()}
    data = d[keys + ['target']]
    del d
    config = dict(parameters=PARAMS, groups=groups, columns=columns, validation_days=[2,3,4],
                  gap_days=1, versions=dict(lightgbm=lgb.__version__, pandas=pd.__version__, numpy=np.__version__))
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf8')
    reports = []
    for name, cols in columns.items():
        start = perf_counter()
        x = matrix[cols]
        def predict(train, candidates):
            return rank_matrices(train, x.loc[train.index], x.loc[candidates.index])
        oof, report = cross_validate(data, predict)
        if not oof[keys].reset_index(drop=True).equals(raw[keys]) or not np.isfinite(oof.score).all():
            raise ValueError('OOF rows do not match the baseline or scores are invalid')
        order = top_ten(oof)
        changed = pd.Series({sid: items != raw_order[sid] for sid, items in order.items()})
        days = oof.drop_duplicates('search_id').set_index('search_id').day
        changed_day = changed.groupby(days).mean()
        report['changed_top10_vs_raw'] = [changed.mean() if day=='all' else changed_day[int(day)] for day in report.day]
        for control in ['raw_pctr','rank_pctr']:
            report['delta_vs_'+control] = report.ndcg10 - report.day.map(baseline[control])
        report.insert(0,'model',name)
        report['runtime_seconds'] = round(perf_counter()-start,1)
        oof.to_parquet(out / f'{name}.parquet',compression='zstd',index=False)
        reports.append(report)
        pd.concat(reports,ignore_index=True).to_csv(out / 'metrics.csv',index=False)
        print(report.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
