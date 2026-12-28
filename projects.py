"""Portable, data-free workflow configurations. No deserialization of model objects."""
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
import pandas as pd
import sklearn
from mlcore import MODELS, parse_pipeline, run_pipeline, check_decision, clean_frame
from experiment import presets
from threshold import guard, signature

VERSION='0.15.0'
LIMIT=512*1024
RANGES={'n_estimators':(10,500),'max_depth':(0,30),'n_neighbors':(1,100),
        'n_clusters':(2,30),'min_samples':(2,200),'alpha':(.0001,10000),
        'C':(.0001,1000),'eps':(.001,100)}
METRICS={'classification':['Accuracy','Weighted F1','Macro precision','Macro recall'],
         'regression':['RMSE','MAE'],'clustering':['Silhouette','Clusters']}
PARAMS={'balance':['method'],'cleaner':['rules'],'impute':['numeric'],'scale':['method'],'select_features':['columns'],
        'model':['algorithm',*RANGES],'evaluate':['cv_folds'],'split':['test_size','seed','strategy','key']}


def require(condition,msg='Invalid project settings.'):
    if not condition:
        raise ValueError(msg)


def fields(obj,required,optional=()):
    require(type(obj) is dict and set(required)<=set(obj)<=set(required)|set(optional),
            'Missing or unexpected project fields.')


def number(v,lo,hi,integer=False):
    require(type(v) in ((int,) if integer else (int,float)) and lo<=v<=hi,'Invalid numeric setting.')


def stamp(v):
    require(type(v) is str and len(v)<=40 and datetime.fromisoformat(v.replace('Z','+00:00')).tzinfo is not None)


def unique(pairs):
    require(len(dict(pairs))==len(pairs),'Duplicate JSON field.')
    return dict(pairs)


def read(raw):
    require(0<len(raw)<=LIMIT,'Project must be at most 512 KiB.')
    try:
        value=json.loads(raw.decode('utf-8-sig'),object_pairs_hook=unique)
        json.dumps(value,allow_nan=False,ensure_ascii=False).encode()
        return value
    except (ValueError,UnicodeError,RecursionError):
        raise ValueError('Invalid project JSON. Choose a Studio project file.')


def identity(df):
    schema=[[str(k),str(v)] for k,v in df.dtypes.items()]
    digest=hashlib.sha256(json.dumps(schema).encode())
    digest.update(pd.util.hash_pandas_object(df,index=True).values.tobytes())
    if 'csv_source' in df.attrs:
        digest.update(df.attrs['csv_source'])
    return dict(schema=schema,rows=len(df),fingerprint=digest.hexdigest())


def validate_config(df,p):
    nodes,target=p['nodes'],p['target']
    cfg=parse_pipeline(nodes)
    require(target is None or (type(target) is str and target in df),'Unknown target column.')
    for n in nodes:
        fields(n,['type','params'])
        name=n['type']
        fields(n['params'],PARAMS.get(name,[]),['decision'] if name=='evaluate' else [])
    model=cfg['model']
    require(model['algorithm'] in MODELS,'Unknown model.')
    task=MODELS[model['algorithm']][0]
    for key,(lo,hi) in RANGES.items():
        number(model[key],lo,hi,key not in ('alpha','eps','C'))
    require(cfg.get('impute',{}).get('numeric','mean') in ('mean','median','most_frequent'))
    require(cfg.get('scale',{}).get('method','standard') in ('standard','minmax','robust'))
    split=cfg.get('split')
    if split:
        number(split['test_size'],.1,.5)
        number(split['seed'],0,999999,True)
        require(split['strategy'] in ('random','group','time'))
        require(type(split['key']) is str and (not split['key'] or split['key'] in df))
    rules=cfg.get('cleaner',{}).get('rules',[])
    require(type(rules) is list and len(rules)<=12)
    for r in rules:
        fields(r,['column','op'],['kind','format','value'])
        require(r.get('kind','text') in ('number','text') and r.get('format','%Y-%m-%d') in ('%Y-%m-%d','%d/%m/%Y','%m/%d/%Y'))
        require(type(r.get('value','')) is str and len(r.get('value',''))<=256)
    cols=cfg.get('select_features',{}).get('columns',[])
    require(type(cols) is list and len(cols)<=220 and all(type(c) is str for c in cols) and len(set(cols))==len(cols))
    ev=cfg.get('evaluate',{})
    require(type(ev.get('cv_folds',0)) is int and ev.get('cv_folds',0) in (0,3,5))
    if task=='clustering':
        require('balance' not in cfg,'Remove Balance Classes for clustering.')
        require(not split or split['strategy']=='random')
        require('decision' not in ev)
        cleaned=clean_frame(df,rules,target)
        require(all(c in cleaned for c in cols))
    else:
        # Prepare the training partition for validation only. Never call fit.
        _,y,_,_,_,plan=run_pipeline(df,nodes,target,training_partition=True)
        if 'decision' in ev:
            d=ev['decision']
            fields(d,['positive','threshold','fp_cost','fn_cost'])
            require(task=='classification' and not (model['algorithm']=='svc' and plan['strategy']!='random'))
            check_decision(d,sorted(y.unique()))
    lab=p['lab']
    if lab is not None:
        fields(lab,['task','target','algorithms','metric','folds','search'])
        require(lab['task'] in ('classification','regression') and lab['metric'] in METRICS[lab['task']])
        require(lab['target']=='' or lab['target'] in df)
        number(lab['folds'],2,5,True)
        keys=lab['algorithms']
        require(type(lab['search']) is bool and type(keys) is list and len(keys)<=5 and len(set(keys))==len(keys)
                and all(k in MODELS and MODELS[k][0]==lab['task'] for k in keys),'Choose at most five compatible Lab models.')
    require(type(p['history']) is list and len(p['history'])<=20)
    for h in p['history']:
        fields(h,['at','scope','algorithm','strategy','metric','score','sd','seconds','folds','rows','target','cutoff'],['params','weight'] if isinstance(h,dict) and h.get('scope')=='CV' else ['weight'])
        stamp(h['at'])
        require(h.get('weight','none') in ('none','balanced'))
        require(h['algorithm'] in MODELS and h['strategy'] in ('time','random','group','none'))
        kind=MODELS[h['algorithm']][0]
        require(h['scope'] in (['In sample'] if kind=='clustering' else ['Holdout','CV']))
        require(h['metric'] in METRICS[kind] and (h['target'] is None or h['target'] in df))
        number(h['rows'],1,100000,True)
        number(h['seconds'],0,1e7)
        number(h['score'],-1e300,1e300)
        if h['scope']=='CV':
            require(h.get('params') in presets(h['algorithm']) and all(type(v) in (int,float) for v in h['params'].values()))
            number(h['folds'],2,5,True)
            number(h['sd'],0,1e300)
        else:
            require(h['folds']==0 and h['sd'] is None)
        if h['cutoff'] is not None: number(h['cutoff'],0,1)


def save(df,payload):
    fields(payload,['dataset','nodes','target','history','lab'])
    guard(payload)
    p=deepcopy(payload)
    p.pop('dataset')
    ev=parse_pipeline(p['nodes']).get('evaluate',{})
    if 'decision' in ev: ev['decision'].pop('signature')
    validate_config(df,p)
    p.update(format='VisualML.project',version=1,studio=VERSION,saved=datetime.now(timezone.utc).isoformat(),
             data=identity(df),sklearn=sklearn.__version__,pandas=pd.__version__)
    raw=json.dumps(p,ensure_ascii=False,allow_nan=False,indent=2).encode()
    require(len(raw)<=LIMIT,'Project exceeds 512 KiB.')
    return raw


def restore(df,key,p):
    require(isinstance(p,dict) and p.get('format')=='VisualML.project',
            'Not a Studio project. v0.7 Lab summaries and notebooks cannot restore a full workflow.')
    require(type(p.get('version')) is int and p['version']==1 and p.get('studio') in ('0.8.0','0.9.0','0.10.0','0.10.1','0.10.2','0.10.3','0.10.4','0.10.5','0.11.0','0.12.0','0.13.0','0.13.1','0.13.2','0.13.3','0.13.4','0.13.5','0.13.6','0.13.7','0.13.8','0.13.9','0.14.0',VERSION),'Unsupported project version.')
    fields(p,['format','version','studio','saved','data','pandas','sklearn','nodes','target','lab','history'])
    stamp(p['saved'])
    require(all(isinstance(p[k],str) and len(p[k])<=64 for k in ('sklearn','pandas')))
    if 'csv_source' in df.attrs and p['studio'] not in ('0.13.2','0.13.3','0.13.4','0.13.5','0.13.6','0.13.7','0.13.8','0.13.9','0.14.0',VERSION):
        raise ValueError('Older CSV projects cannot confirm exact text. Rebuild with the original CSV and check types.')
    require(p['data']==identity(df),'Dataset mismatch. Attach the original CSV or reload the same sample, including row order.')
    validate_config(df,p)
    ev=parse_pipeline(p['nodes']).get('evaluate',{})
    if 'decision' in ev:
        ev['decision']['signature']=signature(dict(dataset=key,target=p['target'],nodes=p['nodes']))
    return p
