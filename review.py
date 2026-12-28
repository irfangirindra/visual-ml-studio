import re
import pandas as pd
from mlcore import clean_frame, parse_pipeline, MODELS, supervised_split, split_settings


def inspect_features(df,nodes,target):
    cfg = parse_pipeline(nodes)
    task = MODELS.get(cfg['model'].get('algorithm'),(None,))[0]
    if task not in ('classification','regression') or target not in df:
        raise ValueError('Choose a supervised model and target first.')
    _,source_key=split_settings(cfg,target)
    if source_key and source_key not in df: raise ValueError("Select a source column for the split.")
    df = clean_frame(df,cfg.get('cleaner',{}).get('rules',[]),target)
    if 'drop_duplicates' in cfg:
        df = df.drop_duplicates()
    df = df[df[target].notna()]
    split = cfg.get('split',{})
    seed = max(0,min(int(split.get('seed',42)),2**32-1))
    size = float(split.get('test_size',.2))
    if not .1 <= size <= .5 or len(df)<12:
        raise ValueError('Use 12+ rows and a 10–50% holdout.')
    X,_,y,_,plan = supervised_split(df,df.drop(columns=target),target,task,cfg,seed,size)
    split_key=plan['summary']['key']
    if split_key: X=X.drop(columns=split_key)
    # Bound pairwise work. Only sample within the reserved training partition.
    sample = X.sample(min(len(X),2000),random_state=seed)
    numeric = sample.select_dtypes(include='number')
    corr = numeric.corr(min_periods=8)
    seen, items = {}, []
    for col, x in X.items():
        flags = []
        unique, valid = x.nunique(), x.count()
        if unique <= 1:
            flags.append(f'{unique} distinct non-null values')
        if x.isna().mean() >= .4:
            flags.append(f'{x.isna().mean():.1%} missing')
        if valid >= 10 and unique/valid >= .95 and (
                re.search(r'(^|[ _-])(id|uuid|key|index)($|[ _-])|_id$',col,re.I)
                or not pd.api.types.is_numeric_dtype(x)
                or (pd.api.types.is_integer_dtype(x) and x.is_monotonic_increasing)):
            flags.append(f'Possible identifier · {unique}/{valid} unique')
        if unique > 1:
            signature = pd.util.hash_pandas_object(sample[col],index=False).values.tobytes()
            if signature in seen and x.equals(X[seen[signature]]):
                flags.append('Exact duplicate of '+seen[signature])
            else:
                seen[signature] = col
            if col in corr:
                peers = corr[col].drop(col).dropna()
                if len(peers) and peers.abs().max() >= .95:
                    other = peers.abs().idxmax()
                    flags.append(f'{other} · r = {peers[other]:.3f} ({int(sample[[col,other]].dropna().shape[0])} pairs)')
            if x.astype(str).equals(y.astype(str)):
                flags.append(f'Possible leakage · matches target in all {len(y)} rows')
            elif task=='regression' and col in numeric and valid >= 10 and abs(x.corr(y)) >= .995:
                flags.append(f'Check availability at prediction · target r = {x.corr(y):.4f}')
            elif re.search(r'(^|[_ -])(outcome|label|target|post|future|result)($|[_ -])',col,re.I):
                flags.append('Possible post-outcome field · check source timestamp')
        items.append(dict(name=col, reasons=flags, advice='Drop candidate' if unique<=1 else 'Review' if flags else 'Keep'))
    return dict(split=plan["summary"],rows=len(X),items=items)
