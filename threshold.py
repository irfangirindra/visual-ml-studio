"""Binary policy comparison. Never fit or score against the held-out partition."""
import hashlib
import json
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from mlcore import validation_folds, validate_training_folds
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits
from mlcore import MODELS, parse_pipeline, model_for, run_pipeline, decision_stats, probabilities


def signature(payload):
    # Bind the preview to the immutable upload handle and all non-policy settings.
    settings={k:payload.get(k) for k in ('dataset','target','nodes')}
    settings=json.loads(json.dumps(settings))
    for node in settings['nodes']:
        if node['type']=='evaluate':
            node['params'].pop('decision',None)
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def guard(payload):
    cfg=parse_pipeline(payload.get('nodes'))
    d=cfg.get('evaluate',{}).get('decision')
    if d is not None and (not isinstance(d,dict) or d.get('signature')!=signature(payload)):
        raise ValueError('Workflow changed. Reopen Threshold Lab and apply a new policy.')


def validate(df,payload):
    nodes=payload['nodes']
    cfg=parse_pipeline(nodes)
    key=cfg['model'].get('algorithm')
    if 'evaluate' not in cfg or MODELS.get(key,(None,))[0]!='classification':
        raise ValueError('Threshold Lab requires Evaluate and a binary classifier.')
    if len(df)>5000 or df.size>250000:
        raise ValueError('Threshold Lab supports up to 5,000 rows and 250,000 cells.')
    X,y,prep,seed,held,plan=run_pipeline(df,nodes,payload.get('target'),training_partition=True)
    classes=sorted(y.unique())
    if len(classes)!=2:
        raise ValueError('Choose a target with exactly two classes.')
    counts=y.value_counts()
    k=min(5,int(counts.min()))
    if k<2:
        raise ValueError('Each class needs at least two training examples after splitting.')
    if plan['strategy']!='random' and key=='svc':
        raise ValueError('SVC uses random internal calibration. Choose another model for structured thresholds.')
    est=model_for(key,cfg['model'],seed,cfg.get('balance'))
    if not hasattr(est,'predict_proba'):
        raise ValueError('Model does not support probabilities.')
    oof=np.full((len(y),2),np.nan)
    for k in range(k,1,-1):
        try:
            cv,reports=validation_folds(plan,y,k)
            break
        except ValueError:
            if k==2: raise
    validate_training_folds(X,cv)
    with threadpool_limits(limits=1):
        for train,valid in cv:
            pipe=Pipeline([('prep',clone(prep)),('model',clone(est))])
            pipe.fit(X.iloc[train],y.iloc[train])
            for i,c in enumerate(classes):
                oof[valid,i]=probabilities(pipe,X.iloc[valid],c)
    total=len(y)
    covered=np.isfinite(oof).all(axis=1)
    y=y.iloc[covered]
    oof=oof[covered]
    counts=y.value_counts()
    policies=[]
    for i,c in enumerate(classes):
        scores=oof[:,i]
        precision,recall,_=precision_recall_curve(y==c,scores)
        rows=[decision_stats(y,scores,c,t/100) for t in range(101)]
        policies.append(dict(label=c,support=int(counts[c]),rows=rows,
                             curve=np.column_stack([recall,precision]).tolist()))
    return dict(split=plan["summary"],validation=reports,covered=len(y),folds=k,train=total,held=held,policies=policies,signature=signature(payload))
