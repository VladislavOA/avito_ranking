"""Feature matrices for the Avito temporal experiments."""
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize(s):
    return s.fillna('').str.lower().str.replace('ё', 'е').str.replace('[скрыто]', ' ', regex=False).str.replace(r'[^\w]+', ' ', regex=True).str.strip()


@lru_cache(maxsize=30000)
def words(s):
    return frozenset(s.split())


FEATURE_GROUPS = (
    "pctr_context", "price_age", "lexical", "numbers_models",
    "item_revisit", "category_preferences", "search_context",
)


@lru_cache(maxsize=30000)
def identifiers(text):
    numbers = frozenset(re.findall(r"\d+", text))
    models = frozenset(token for token in words(text)
                       if any(c.isalpha() for c in token) and any(c.isdigit() for c in token))
    return numbers, models


def lexical_match(query, title):
    required, offered = words(query), words(title)
    if not required or not offered:
        return (np.nan,) * 4
    missing = len(required - offered)
    phrase = f" {query} " in f" {title} "
    return (1 - missing / len(required), missing == 0, phrase, missing)


def identifier_match(query, title):
    """Mismatch means both texts contain numbers but share none of them."""
    required, models = identifiers(query)
    offered, title_models = identifiers(title)
    query_has_number = bool(required) if query else np.nan
    query_has_model = bool(models) if query else np.nan
    number_coverage = len(required & offered) / len(required) if required and title else np.nan
    model_coverage = len(models & title_models) / len(models) if models and title else np.nan
    mismatch = required.isdisjoint(offered) if required and offered else np.nan
    return query_has_number, query_has_model, number_coverage, model_coverage, mismatch


def features(d, blocks=()):
    """Raw pctr baseline plus selected FEATURE_GROUPS; pass complete search groups.

    Example: features(d, ["pctr_context", "item_revisit"]). TF-IDF and
    historical target statistics are separate fold-fitted extensions.
    """
    selected = {blocks} if isinstance(blocks, str) else set(blocks)
    unknown = selected.difference(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}. Choose from {FEATURE_GROUPS}")
    x = d[["pctr"]].copy()
    g = d.groupby("search_id", sort=False)
    if "pctr_context" in selected:
        x["size"] = g.pctr.transform("size")
        x["pctr_rank"] = g.pctr.rank(pct=True)
        x["pctr_gap"] = g.pctr.transform("max") - d.pctr
        x["pctr_median"] = g.pctr.transform("median")
    if "price_age" in selected:
        x[["price", "item_age_days"]] = d[["price", "item_age_days"]]
        x["price_zero"] = d.price.eq(0).where(d.price.notna())
        x["price_rank"] = g.price.rank(pct=True)
        x["item_age_days_rank"] = g.item_age_days.rank(pct=True)
        x["price_center"] = np.log1p(d.price) - np.log1p(g.price.transform("median"))
    if selected.intersection(("lexical", "numbers_models")):
        query, title = normalize(d["query"]), normalize(d.title)
        definitions = [
            ("lexical", lexical_match, ["coverage", "all_words", "phrase", "missing_words"]),
            ("numbers_models", identifier_match, ["query_has_number", "query_has_model",
             "number_coverage", "model_coverage", "number_mismatch"]),
        ]
        for group, match, columns in definitions:
            if group in selected:
                matrix = np.empty((len(d), len(columns)), dtype=np.float32)
                for row, (q, t) in enumerate(zip(query, title)):
                    matrix[row] = match(q, t)
                x[columns] = matrix
                if group == "lexical":
                    x[["query_available", "title_available"]] = d[["query_available", "title_available"]]
    if "item_revisit" in selected:
        cols = ["user_item_views_7d", "user_item_hours_since_view"]
        x[cols] = d[cols]
        x["repeat"] = d.user_item_views_7d.gt(0).where(d.user_item_views_7d.notna())
    if "category_preferences" in selected:
        cols = ["user_logcat_views_7d", "user_logcat_view_share_7d", "user_logcat_hours_since_view",
                "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"]
        x[cols] = d[cols]
        x["price_distance"] = d.price_vs_user_logcat_median_7d.abs()
        x["reference_price_available"] = d.user_logcat_median_view_price_7d.notna()
    if "search_context" in selected:
        cols = ["category", "location_id", "user_known", "user_history_present", "user_views_7d"]
        x[cols] = d[cols]
        # Some candidate rows have missing query text. Use the available query of the search.
        length = normalize(d["query"]).str.len()
        x["query_length"] = length.groupby(d.search_id, sort=False).transform("max")
    return x.astype("float32")


def add_similarity(train, valid, x, v):
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3,4),max_features=50000,
                                 dtype=np.float32,min_df=2)
    corpus = normalize(pd.concat([train.title,train['query']]).drop_duplicates())
    vectorizer.fit(corpus)
    for d, matrix in [(train,x),(valid,v)]:
        values = []
        for start in range(0,len(d),10000):
            chunk = d.iloc[start:start+10000]
            q = vectorizer.transform(normalize(chunk['query']))
            t = vectorizer.transform(normalize(chunk.title))
            values.extend(np.asarray(q.multiply(t).sum(axis=1)).ravel())
        matrix['tfidf'] = values
        matrix['tfidf_rank'] = matrix.tfidf.groupby(d.search_id).rank(pct=True)


def add_history(train, valid, x, v):
    for cols in [['query'],['item_id'],['category','location_id']]:
        def keys(d):
            if cols==['query']:
                return normalize(d['query'])
            if len(cols)==1:
                return d[cols[0]]
            return pd.MultiIndex.from_frame(d[cols])
        k = keys(train)
        for matrix in [x,v]:
            matrix['count_'+'_'.join(cols)] = 0.
            matrix['rate_'+'_'.join(cols)] = np.nan
        for day in sorted(train.day.unique().tolist())+[None]:
            mask = train.day.le(day-2) if day is not None else np.ones(len(train),bool)
            if not mask.any():
                continue
            action=train.loc[mask,'target'].gt(0)
            group = k[mask]
            if isinstance(group,pd.MultiIndex):
                group=group.to_flat_index()
            stats = action.groupby(group,sort=False).agg(['size','sum'])
            rate=(stats['sum']+50*action.mean())/(stats['size']+50)
            dest,rows = (x,train[train.day.eq(day)]) if day is not None else (v,valid)
            lookup=keys(rows)
            if isinstance(lookup,pd.MultiIndex):
                lookup=lookup.to_flat_index()
            dest.loc[rows.index,'count_'+'_'.join(cols)] = stats['size'].reindex(lookup).fillna(0).to_numpy()
            dest.loc[rows.index,'rate_'+'_'.join(cols)] = rate.reindex(lookup).fillna(action.mean()).to_numpy()
