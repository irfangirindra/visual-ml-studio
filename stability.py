"""Descriptive two-sample screening and frozen model monitoring."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, mean_absolute_error, recall_score, precision_score
from threadpoolctl import threadpool_limits
from mlcore import csv_tokens, scoring_number, numeric_values, clean_frame, classify, clean

class ReviewError(ValueError):
    pass


def distance(a,b,numeric):
    if numeric:
        points=np.union1d(a,b)
        def cdf(v):
            return np.searchsorted(np.sort(v),points,side='right')/len(v)
        return float(np.max(np.abs(cdf(a)-cdf(b))))
    return float(a.value_counts(normalize=True).sub(b.value_counts(normalize=True),fill_value=0).abs().sum()/2)


def compare(s,text):
    if not isinstance(text,str) or len(text.encode())>2*1024**2:
        raise ReviewError('Use a UTF-8 CSV up to 2 MiB.')
    try:
        # Read lexical tokens once. Saved rules run before the fitted
        # numeric / text contract is applied, even for a token-free file.
        raw=csv_tokens(text.encode())
    except Exception:
        raise ReviewError('Check CSV headers, encoding and field counts.')
    if not 1<=len(raw)<=5000 or raw.size>250000:
        raise ReviewError('Use 1–5,000 rows and at most 250,000 cells.')
    target=s['workflow']['target']
    ref=s['reference']
    base=s['baseline']
    missing=[c for c in s['raw'] if c not in raw]
    if any(r['column'] in missing for r in s['rules']):
        raise ReviewError('Missing cleaning inputs: '+', '.join(missing))
    try:
        for field in s['fields']:
            col=field['name']
            if col in raw and field['kind']=='number':
                raw[col]=raw[col].map(lambda v:scoring_number(v,col))
        frame=clean_frame(raw,s['rules'],target,scoring=True)
    except ValueError as exc:
        raise ReviewError(str(exc)) from exc
    except Exception:
        raise ReviewError('Recent rows cannot pass the saved cleaning rules. Check inputs and filters.')
    if 'drop_duplicates' in s['cfg']:
        frame=frame.drop_duplicates()
    result=dict(training=len(ref),holdout=base['test_rows'],uploaded=len(raw),recent=len(frame),
                features=[],metrics=[],warnings=[],missing=missing)
    def stop(reason):
        result['reason']=reason+' Performance and relevance unverified.'
        return clean(result)
    X=pd.DataFrame(index=frame.index)
    invalid=False
    for c in ref:
        num=c in s['numeric']
        item=dict(name=c,measure='KS' if num else 'TV',action='Review',flags=[])
        result['features'].append(item)
        if c not in frame:
            item['flags'].append('Missing column')
            invalid=True
            continue
        v=frame[c]
        if num:
            values=numeric_values(v)
            if (values.isna() & v.notna()).any() or np.isinf(values).any():
                item['flags'].append('Invalid numbers')
                invalid=True
                continue
        else:
            values=v.map(lambda x:str(x) if pd.notna(x) else np.nan)
        X[c]=values
        a,b=ref[c].dropna(),values.dropna()
        delta=float(values.isna().mean()-ref[c].isna().mean())
        item.update(delta=delta,train_n=len(a),recent_n=len(b))
        if abs(delta)>=.1-1e-12:item['flags'].append('Missingness')
        if not num and len(b):
            item['unseen']=float((~b.isin(a)).mean())
            if item['unseen']>=.05:item['flags'].append('Unseen levels')
        if min(len(a),len(b))<30:
            item['flags'].append('Few observations')
        else:
            item['distance']=distance(a,b,num)
            if item['distance']>=.2-1e-12:item['flags'].append('Distribution')
        if not item['flags']:item['action']='No drift flag'
    if min(len(frame),len(ref),base['test_rows'])<100:
        result['warnings'].append('A sample has fewer than 100 rows. Estimates can be unstable.')
    if invalid or missing:return stop('Incompatible feature schema.')
    if target not in frame:return stop('No target column.')
    if frame[target].isna().any():return stop('Incomplete labels.')
    if min(len(frame),base['test_rows'])<30:return stop('Need at least 30 recent and 30 holdout rows.')
    if X.isna().any().any() and 'impute' not in s['cfg']:return stop('Missing inputs require fitted imputation.')
    model,d=s['model'],s['decision']
    cls=s['task']=='classification'
    y=frame[target].astype(str) if cls else numeric_values(frame[target])
    if cls:
        if set(y)!=set(model.classes_):return stop('Expected all trained classes and no unknown labels.')
        if min(y.value_counts().min(),min(row['test'] for row in base['split']['classes']))<10:
            result['warnings'].append('Fewer than 10 cases in a class. Interpret class metrics cautiously.')
    elif not np.isfinite(y).all():return stop('Invalid numeric labels.')
    def predict(est,data):
        return classify(est,data,d) if d else est.predict(data)
    def score(est,data,labels):
        pred=predict(est,data)
        return accuracy_score(labels,pred) if cls else -mean_absolute_error(labels,pred)
    pred=predict(model,X)
    name='Accuracy' if cls else 'MAE'
    original=base['metrics'][name]
    result['metrics'].append([name,original,accuracy_score(y,pred) if cls else mean_absolute_error(y,pred)])
    if cls:
        for key,fn in [('Precision',precision_score),('Recall',recall_score)]:
            result['metrics'].append([key+' (weighted)',base['metrics'][key+' (weighted)'],fn(y,pred,average='weighted',zero_division=0)])
    if d:result['policy']=dict(positive=d['positive'],threshold=d['threshold'])
    imp=base['plots'].get('importance')
    if not imp:
        result['reason']='Performance measured. No comparable holdout importance. Relevance unverified.'
        return clean(result)
    before={i['label']:i['value'] for i in imp}
    seed=s['cfg'].get('split',{}).get('seed',42)
    with threadpool_limits(limits=1):
        perm=permutation_importance(model,X,y,n_repeats=3,random_state=seed,scoring=score,n_jobs=1)
    for item,now,sd in zip(result['features'],perm.importances_mean,perm.importances_std):
        old=before[item['name']]
        item.update(previous=old,current=now,spread=sd)
        floor=.05 if cls else .1*original
        if old>0 and old-now>max(floor,abs(old)*.5,2*sd):
            item['flags'].append('Lower contribution')
            item['action']='Re-evaluate'
    return clean(result)
