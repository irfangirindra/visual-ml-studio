"""Score raw inputs against one already fitted supervised pipeline."""
import csv
import io
import json
from itertools import islice
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from mlcore import clean_frame, classify, lexical_inputs, scoring_number


def session(df,payload,fit):
    cfg=fit['cfg']
    rules=cfg.get('cleaner',{}).get('rules',[])
    train=fit.pop('train')
    names=list(train.columns)
    # A pure split key is metadata. Retain its rules only if they feed
    # selected calendar inputs or determine eligibility at scoring time.
    split=cfg.get('split',{})
    key=split.get('key') if split.get('strategy') in ('group','time') else None
    if key:
        family={key}
        for rule in rules:
            if rule['column'] in family and rule['op']=='date':
                family.update(rule['column']+'_'+k for k in ('year','month','weekday'))
        filters={'missing','present','eq','ne','gt','ge','lt','le'}
        if not family.intersection(names) and not any(r['column'] in family and r['op'] in filters for r in rules):
            rules=[r for r in rules if r['column'] not in family]
    inputs=set(names)|{r['column'] for r in rules}
    raw=[c for c in df if c in inputs and c!=payload['target']]
    if not raw:
        raise ValueError('No raw inputs for prediction.')
    df=lexical_inputs(df,rules)
    fields=[]
    for col in raw:
        values=df.loc[train.index,col].dropna()
        typ=df[col].dtype
        number=pd.api.types.is_numeric_dtype(typ) and not pd.api.types.is_bool_dtype(typ)
        sample=values.drop_duplicates()
        if number and len(sample):
            # Actual observed percentile values, never from the test partition.
            sample=values.sort_values().iloc[np.linspace(0,len(values)-1,7).round().astype(int)].drop_duplicates()
        else:
            sample=values.value_counts().head(8).index
        date=next((r['format'] for r in rules if r['column']==col and r['op']=='date'),None)
        fields.append(dict(name=col,kind='number' if number else 'date' if date=='%Y-%m-%d' else 'text',
                           examples=[str(v) for v in sample],date=date))
    domain={}
    for c in names:
        x=train[c].dropna()
        domain[c]=(x.min(),x.max()) if c in fit['numeric'] and len(x) else set(x)
    return dict(**fit,workflow=payload,fields=fields,raw=raw,features=names,rules=rules,
                domain=domain,first=int(train.index[0])+1)


def raw_row(df,s,index):
    if type(index) is not int or not 1<=index<=len(df):
        raise ValueError(f'Choose a source row from 1 to {len(df)}.')
    row={}
    for c in s['raw']:
        value=df[c].iloc[index-1]
        row[c]=None if pd.isna(value) else str(value)
    return row


def raw_values(s,row):
    if not isinstance(row,dict) or set(row)!=set(s['raw']):
        raise ValueError('Inputs must match the raw schema exactly. Omit targets and derived fields.')
    values={}
    for field in s['fields']:
        c=field['name']
        v=row[c]
        if v is None or v=='':
            values[c]=np.nan
            continue
        if not isinstance(v,(str,int,float)) or isinstance(v,bool) or len(str(v))>4096:
            raise ValueError(f'{c}: invalid input or over 4096 characters.')
        values[c]=scoring_number(v,c) if field['kind']=='number' else str(v)
    return values


def clean_block(s,rows,offset):
    """Keep original record numbers through every row-local filter."""
    frame=pd.DataFrame(rows,index=range(offset,offset+len(rows)))
    for field in s['fields']:
        if field['kind']!='number':
            frame[field['name']]=frame[field['name']].astype(object)
    excluded={}
    for rule in s['rules']:
        before=frame.index
        try:
            frame=clean_frame(frame,[rule],scoring=True)
        except ValueError as exc:
            if 'removed all rows' not in str(exc):
                raise
            frame=frame.iloc[:0]
        for i in before.difference(frame.index):
            excluded[i]='Row excluded by the cleaning filter on '+rule['column']+'.'
        if frame.empty:
            break
    return frame,excluded


def checked_features(s,frame):
    notes={i:[] for i in frame.index}
    for c in s['features']:
        values=frame[c]
        missing=values.isna()
        if missing.any() and 'impute' not in s['cfg']:
            raise ValueError(f'{c}: missing after cleaning and no fitted imputer.')
        for i in values.index[missing]:
            notes[i].append(f'{c}: missing after cleaning, using fitted imputation.')
        if c in s['numeric']:
            lo,hi=s['domain'][c]
            outside=~missing & ~values.between(lo,hi)
            warning=f'{c}: outside the observed training range.'
        else:
            frame[c]=values.map(lambda v:str(v) if pd.notna(v) else np.nan)
            outside=~missing & ~frame[c].isin(s['domain'][c])
            warning=f'{c}: unseen category, encoded as zeros.'
        for i in values.index[outside]:
            notes[i].append(warning)
    return frame[s['features']],notes


def prepare(df,s,row):
    frame,excluded=clean_block(s,[raw_values(s,row)],0)
    if excluded:
        raise ValueError(excluded[0]+' Try a different value or source row.')
    X,notes=checked_features(s,frame)
    return X,notes[0]


def score(s,frames):
    X=pd.concat(frames,ignore_index=True)
    model=s['model']
    d=s['decision']
    pred=classify(model,X,d) if d else model.predict(X)
    if s['task']=='regression':
        if not np.isfinite(pred).all():
            raise ValueError('Non-finite prediction. Check input ranges.')
        return [dict(value=float(v)) for v in pred]
    probs=model.predict_proba(X) if hasattr(model,'predict_proba') else None
    if probs is not None and not np.isfinite(probs).all():
        raise ValueError('Probabilities unavailable for these inputs.')
    return [dict(value=str(v),probabilities=probs[i].tolist() if probs is not None else None)
            for i,v in enumerate(pred)]


def predict(df,s,p):
    index=p.get('index',s['first'])
    original=raw_row(lexical_inputs(df,s['rules']),s,index)
    row=p.get('values',original)
    base,notes=prepare(df,s,original)
    current,warnings=prepare(df,s,row)
    frames=[base,current]
    probes=[]
    col=s['raw'][0] if p.get('initial') else p.get('vary')
    if col is not None:
        if col not in s['raw']:
            raise ValueError('Select an available input.')
        for v in s['fields'][s['raw'].index(col)]['examples']:
            try:
                variant,flags=prepare(df,s,{**row,col:v})
                frames.append(variant)
                probes.append(dict(input=v,position=len(frames)-1,warnings=flags))
            except ValueError as e:
                probes.append(dict(input=v,error=str(e)))
    predictions=score(s,frames)
    for probe in probes:
        if 'position' in probe:
            probe.update(predictions[probe.pop('position')])
    return dict(index=index,count=len(df),fields=s['fields'],original=original,
                baseline=predictions[0],current=predictions[1],baseline_notes=notes,warnings=warnings,
                probes=probes,classes=list(getattr(s['model'],'classes_',[])),decision=s['decision'],
                features=s['features'],task=s['task'])


BATCH_ROWS=10000
BATCH_BYTES=4*1024**2
BATCH_CELLS=250000
BLOCK=256
OUTPUT_BYTES=8*1024**2


def batch_block(s,rows,offset,keep_exclusions):
    try:
        frame,excluded=clean_block(s,rows,offset)
        if excluded and not keep_exclusions:
            raise ValueError(next(iter(excluded.values())))
        if frame.empty:
            notes,predictions={},{}
        else:
            X,notes=checked_features(s,frame)
            predictions=dict(zip(X.index,score(s,[X]),strict=True))
    except ValueError as exc:
        # Locate bad inputs without preparing every valid record individually.
        if len(rows)==1:
            raise ValueError(f'Record {offset}: {exc}') from exc
        mid=len(rows)//2
        left=batch_block(s,rows[:mid],offset,keep_exclusions)
        right=batch_block(s,rows[mid:],offset+mid,keep_exclusions)
        return left+right
    return [(predictions[i],notes[i]) if i in predictions else
            (dict(value=None,excluded=True),[excluded[i]]) for i in range(offset,offset+len(rows))]


def batch(df,s,text,keep_exclusions=False):
    if not isinstance(text,str) or len(text.encode())>BATCH_BYTES or '\x00' in text:
        raise ValueError('Use a UTF-8 CSV up to 4 MiB without null bytes.')
    if type(keep_exclusions) is not bool:
        raise ValueError('Choose whether to keep excluded records.')
    reader=csv.reader(io.StringIO(text.removeprefix('\ufeff'),newline=''),strict=True)
    header=next(reader,[])
    if sorted(header)!=sorted(s['raw']):
        raise ValueError('Match these raw headers exactly: '+', '.join(s['raw']))
    def records():
        for i,record in enumerate(reader,1):
            if i>BATCH_ROWS or i*len(header)>BATCH_CELLS:
                raise ValueError('Use at most 10,000 records and 250,000 input cells.')
            if len(record)!=len(header):
                raise ValueError(f'Record {i}: incorrect field count.')
            try:
                yield raw_values(s,dict(zip(header,record)))
            except ValueError as exc:
                raise ValueError(f'Record {i}: {exc}') from exc

    stream=records()
    rows,notes=[],[]
    classes=list(getattr(s['model'],'classes_',[]))
    size=len(json.dumps(classes).encode())
    with threadpool_limits(limits=1):
        while block:=list(islice(stream,BLOCK)):
            results=batch_block(s,block,len(rows)+1,keep_exclusions)
            size+=len(json.dumps(results,ensure_ascii=False,allow_nan=False).encode())
            if size>OUTPUT_BYTES:
                raise ValueError('Scores and notices exceed 8 MiB. Split the CSV into smaller files.')
            for prediction,flags in results:
                rows.append(prediction)
                notes.append(flags)
    if not rows:
        raise ValueError('No records in CSV.')
    return dict(rows=rows,notes=notes,classes=classes,
                excluded=sum(bool(r.get('excluded')) for r in rows))
