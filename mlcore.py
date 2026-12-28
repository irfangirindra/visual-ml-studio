"""Deterministic local CSV profiling and executable sklearn pipelines."""
import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix, classification_report, roc_auc_score, roc_curve, mean_absolute_error,
    mean_squared_error, r2_score, silhouette_score, davies_bouldin_score)
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA

MODELS = {
    'logistic': ('classification', LogisticRegression), 'rf_classifier': ('classification', RandomForestClassifier),
    'tree_classifier': ('classification', DecisionTreeClassifier), 'gb_classifier': ('classification', GradientBoostingClassifier),
    'svc': ('classification', SVC), 'knn_classifier': ('classification', KNeighborsClassifier),
    'naive_bayes': ('classification', GaussianNB),
    'linear': ('regression', LinearRegression), 'ridge': ('regression', Ridge),
    'rf_regressor': ('regression', RandomForestRegressor), 'tree_regressor': ('regression', DecisionTreeRegressor),
    'gb_regressor': ('regression', GradientBoostingRegressor), 'svr': ('regression', SVR),
    'knn_regressor': ('regression', KNeighborsRegressor),
    'kmeans': ('clustering', KMeans), 'dbscan': ('clustering', DBSCAN), 'agglomerative': ('clustering', AgglomerativeClustering)
}
LABELS = {'logistic':'Logistic Regression','rf_classifier':'Random Forest Classifier','tree_classifier':'Decision Tree Classifier',
'gb_classifier':'Gradient Boosting Classifier','svc':'Support Vector Classifier','knn_classifier':'K-Nearest Neighbors Classifier',
'naive_bayes':'Gaussian Naive Bayes','linear':'Linear Regression','ridge':'Ridge Regression','rf_regressor':'Random Forest Regressor',
'tree_regressor':'Decision Tree Regressor','gb_regressor':'Gradient Boosting Regressor','svr':'Support Vector Regressor',
'knn_regressor':'K-Nearest Neighbors Regressor','kmeans':'K-Means','dbscan':'DBSCAN','agglomerative':'Agglomerative Clustering'}

def clean(v):
    if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [clean(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if math.isfinite(v) else None
    if isinstance(v, np.bool_): return bool(v)
    if v is pd.NA or v is pd.NaT: return None
    if isinstance(v, (pd.Timestamp,)): return str(v)
    return v

def normalize(df):
    df=df.copy()
    df.columns=[str(c) for c in df.columns]
    with pd.option_context('future.no_silent_downcasting', True):
        return df.replace([np.inf,-np.inf],np.nan)

def profile(df):
    df=normalize(df); n=len(df)
    numeric=list(df.select_dtypes(include=np.number).columns); cols=[]
    for c in df.columns:
        s=df[c]; valid=s.dropna(); d={'name':c,'dtype':str(s.dtype),'numeric':c in numeric,
            'missing':int(s.isna().sum()),'missing_pct':float(s.isna().mean()*100) if n else 0,
            'unique':int(s.nunique(dropna=True))}
        if c in numeric:
            q=valid.quantile([.25,.75]); iqr=q.iloc[1]-q.iloc[0] if len(valid) else np.nan
            d.update(mean=valid.mean(),std=valid.std(),min=valid.min(),median=valid.median(),max=valid.max(),
                outliers=int(((valid<q.iloc[0]-1.5*iqr)|(valid>q.iloc[1]+1.5*iqr)).sum()) if len(valid) else 0)
            if len(valid):
                counts, edges=np.histogram(valid.to_numpy(dtype=float),bins=min(14,max(1,int(np.sqrt(len(valid))))))
                d['distribution']=[{'label':f'{edges[i]:.2g}–{edges[i+1]:.2g}','count':int(x)} for i,x in enumerate(counts)]
            else: d['distribution']=[]
        else:
            d['distribution']=[{'label':str(k)[:60],'count':int(v)} for k,v in valid.astype(str).value_counts().head(12).items()]
        cols.append(d)
    corr=df[numeric[:24]].corr() if numeric else pd.DataFrame()
    sample=df.head(40).astype(object).where(pd.notna(df.head(40)),None).values.tolist()
    return clean({'rows':n,'columns':len(df.columns),'missing':int(df.isna().sum().sum()),
        'missing_pct':100*float(df.isna().sum().sum())/max(1,n*len(df.columns)),
        'duplicates':int(df.duplicated().sum()),'numeric':len(numeric),'categorical':len(df.columns)-len(numeric),
        'fields':cols,'preview':{'columns':list(df.columns),'rows':sample},
        'correlation':{'columns':list(corr.columns),'values':corr.values.tolist()}})


def scoring_number(value,column):
    """One lexical policy for raw numeric measurements, independent of CSV dtype."""
    import re
    if pd.isna(value) or value=='':
        return np.nan
    text=str(value)
    if not re.fullmatch(r'[+-]?(?:(?:0|[1-9][0-9]*)(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?',text):
        raise ValueError(f'{column}: use a decimal without spaces, separators or padded codes.')
    check_underflow(text)
    number=float(text)
    if not math.isfinite(number) or abs(number)>=2**53:
        raise ValueError(f'{column}: outside safe numeric range.')
    return number


def clean_frame(source, rules, target=None, preview=False, scoring=False):
    """Apply only explicit row-local rules, in order, on a private copy."""
    import operator
    if not isinstance(rules,list) or len(rules)>12:
        raise ValueError('Choose at most 12 cleaning rules.')
    df=normalize(lexical_inputs(source,rules,target))
    df.attrs.pop("csv_source",None)  # Keep source bytes out of train and CV frames.
    steps=[]
    def as_text(value):
        # lexical_inputs restores untouched CSV tokens. Only render actual numbers.
        if pd.isna(value) or isinstance(value,str):
            return value
        if isinstance(value,(float,np.floating)) and value.is_integer():
            return str(int(value))  # includes signed zero
        return str(value)

    def measurements(series, column, prefix):
        # Never turn malformed measurements into imputed observations.
        failures={}
        def parse(v):
            try:
                return scoring_number(v,column)
            except ValueError as exc:
                token=str(v)
                if token.strip()!=token:
                    action='Use Trim spaces first for measurements'
                elif token.lstrip('+-').startswith('0') and token.lstrip('+-')[1:2].isdigit():
                    action='Keep padded codes as To text instead'
                elif 'too small' in str(exc) or 'safe numeric' in str(exc):
                    action='Number too small or large. Rescale first'
                else:
                    action='Correct the value or declare an exact missing token first'
                failures[action]=failures.get(action,0)+1
                return np.nan
        values=series.map(parse)
        if failures:
            details='. '.join(f'{hint} ({n})' for hint,n in failures.items())
            raise ValueError(prefix+f'{sum(failures.values())} incompatible measurements. '+details+'.')
        return values.astype(float)

    compare={'eq':operator.eq,'ne':operator.ne,'lt':operator.lt,
             'le':operator.le,'gt':operator.gt,'ge':operator.ge}
    for i,rule in enumerate(rules,1):
        if not isinstance(rule,dict):
            raise ValueError('Invalid cleaning rule.')
        col,op=rule.get('column'),rule.get('op')
        error=f'Rule {i} · {col}: '
        if not isinstance(col,str) or col not in df:
            raise ValueError(error+'choose an available column.')
        if col==target:
            raise ValueError(error+'the target cannot be cleaned or filtered.')
        s=df[col]
        new=[]
        keep=None
        if op in ('missing','present'):
            keep=s.isna() if op=='missing' else s.notna()
        elif op in compare:
            mode,value=rule.get('kind'),rule.get('value')
            if not isinstance(value,str) or len(value)>256:
                raise ValueError(error+'enter a comparison value.')
            if mode=='number':
                left=measurements(s,col,error)
                try:
                    value=scoring_number(value,col)
                    if not math.isfinite(value) or abs(value)>2**53-1: raise ValueError()
                except ValueError:
                    raise ValueError(error+'enter a plain decimal without spaces or leading padding.')
            elif mode=='text' and op in ('eq','ne'):
                left=s.map(as_text)
            else:
                raise ValueError(error+'use number comparisons or text equality.')
            keep=s.notna() & compare[op](left,value)
        elif op=='missing_token':
            token=rule.get('value')
            if not isinstance(token,str) or not 1<=len(token)<=256:
                raise ValueError(error+'enter a nonempty missing token.')
            if pd.api.types.is_numeric_dtype(s):
                raise ValueError(error+'use a text column for exact token matching.')
            df[col]=s.mask(s.eq(token))
        elif op=='number':
            df[col]=measurements(s,col,error)
        elif op in ('text','trim','lower','upper'):
            text=s.map(as_text).astype(object)
            if op=='trim': text=text.str.strip()
            if op=='lower': text=text.str.lower()
            if op=='upper': text=text.str.upper()
            df[col]=text.where(s.notna(),np.nan)
        elif op=='date':
            fmt=rule.get('format')
            if fmt not in ('%Y-%m-%d','%d/%m/%Y','%m/%d/%Y'):
                raise ValueError(error+'choose a date format.')
            new=[col+'_'+k for k in ('year','month','weekday')]
            if any(k in df or k==target for k in new) or len(df.columns)+3>220:
                raise ValueError(error+'calendar name collision or too many columns.')
            dt=pd.to_datetime(s.astype(str),format=fmt,errors='coerce')
            df[col]=dt.dt.strftime('%Y-%m-%d')
            df[new[0]],df[new[1]],df[new[2]]=dt.dt.year,dt.dt.month,dt.dt.weekday
        else:
            raise ValueError(error+'unknown operation.')
        if keep is not None:
            df=df.loc[keep].copy()
        if preview:
            out=df[col]
            if keep is not None:
                changed=~keep
            else:
                changed=~(s.astype(str).eq(out.astype(str)) | (s.isna() & out.isna()))
                if s.dtype!=out.dtype or new: changed |= s.notna()
            invalid=out.isna().reindex(s.index,fill_value=False) & s.notna()
            ids=list(s.index[invalid][:4])
            ids+=list(s.index[changed & ~invalid][:4-len(ids)])
            ids+=list(s.index[~changed][:4-len(ids)])
            def display(v):
                return None if pd.isna(v) else str(v)[:120]
            examples=[]
            for j in ids:
                examples.append([int(j)+1,display(s.at[j])]+(
                    [display(df.at[j,c]) for c in [col]+new] if j in df.index else ['Dropped']))
            steps.append(dict(column=col,op=op,before=len(s),after=len(out),
                              missing_before=int(s.isna().sum()),missing_after=int(out.isna().sum()),
                              invalid=0 if op=="missing_token" else int(invalid.sum()),
                              masked=int(invalid.sum()) if op=="missing_token" else 0,
                              changed=int(changed.sum()),added=new,examples=examples,
                              types=[str(s.dtype),str(out.dtype)]))
    if preview:
        return dict(before=len(source),after=len(df),missing_before=int(source.isna().sum().sum()),
                    missing_after=int(df.isna().sum().sum()),steps=steps,columns=list(df.columns))
    if df.empty:
        raise ValueError('Cleaning removed all rows. Review your filters.')
    return df

def parse_pipeline(nodes):
    allowed={'balance','cleaner','dataset','eda','drop_duplicates','select_features','impute','encode','scale','split','model','evaluate'}
    if not isinstance(nodes,list) or not nodes or len(nodes)>20: raise ValueError('Use a pipeline of 1–20 nodes.')
    if any(not isinstance(n,dict) or n.get('type') not in allowed for n in nodes): raise ValueError('Unknown pipeline node.')
    kinds=[n['type'] for n in nodes]
    if kinds[0]!='dataset' or kinds.count('dataset')!=1: raise ValueError('Pipeline must start with exactly one Dataset node.')
    if kinds.count('model')!=1: raise ValueError('Add exactly one Model node.')
    mid=kinds.index('model')
    if any(k not in ('evaluate',) for k in kinds[mid+1:]): raise ValueError('Only Evaluation may follow Model.')
    if 'evaluate' in kinds[:mid]: raise ValueError('Evaluation must follow Model.')
    for k in set(kinds):
        if kinds.count(k)>1: raise ValueError(f'Only one {k.replace("_"," ")} node per pipeline.')
    if 'split' in kinds:
        after=kinds[kinds.index('split')+1:mid]
        if after and after!=['balance']: raise ValueError('Only Balance Classes may sit between Split and Model.')
    # The supported v0.1 graph is a single ordered chain, not an arbitrary DAG.
    if 'eda' in kinds and kinds.index('eda')!=1: raise ValueError('Auto EDA profiles the original dataset; place directly after Dataset.')
    if 'cleaner' in kinds and kinds.index('cleaner') != 1+int('eda' in kinds):
        raise ValueError('Place Data Cleaning directly after Dataset or Auto EDA.')
    transforms=[kinds.index(k) for k in ('impute','encode','scale') if k in kinds]
    for k in ('drop_duplicates','select_features'):
        if k in kinds and transforms and kinds.index(k)>min(transforms):
            raise ValueError('Place row/column selection before learned preprocessing.')
    if 'impute' in kinds:
        for k in ('encode','scale'):
            if k in kinds and kinds.index('impute')>kinds.index(k): raise ValueError('Place Impute before Encode and Scale.')
    cfg={n['type']:n.get('params',{}) for n in nodes}
    if any(not isinstance(v,dict) for v in cfg.values()): raise ValueError('Invalid node settings.')
    if 'balance' in cfg:
        if kinds[mid-1]!='balance' or 'split' not in cfg:
            raise ValueError('Place Balance Classes between Train / Test Split and Model.')
        if set(cfg['balance'])!={'method'} or cfg['balance']['method'] not in ('none','balanced'):
            raise ValueError('Choose None or Balanced for class weighting.')
    return cfg


WEIGHTED={'logistic','rf_classifier','tree_classifier','svc'}

def balance_summary(y,method):
    counts=y.value_counts().sort_index()
    return dict(method=method,rows=len(y),ratio=float(counts.max()/counts.min()),
                classes=[dict(label=k,count=int(n),weight=len(y)/(len(counts)*int(n)) if method=='balanced' else 1.)
                         for k,n in counts.items()])


def model_for(key, params, seed, balance=None):
    if key not in MODELS: raise ValueError('Unknown model.')
    cls=MODELS[key][1]
    kw={}
    if balance is not None:
        if MODELS[key][0]!='classification':
            raise ValueError('Balance Classes is classification only. Remove it for other tasks.')
        if balance['method']=='balanced':
            if key not in WEIGHTED:
                raise ValueError('Balanced weights require Logistic Regression, Random Forest, Decision Tree or SVC.')
            # sklearn computes these from the labels of each fit, including CV clones.
            kw['class_weight']='balanced'
    if key.startswith(('rf_','gb_')):
        kw['n_estimators']=max(10,min(500,int(params.get('n_estimators',100))))
        kw['random_state']=seed
    if key.startswith('rf_'): kw['n_jobs']=1
    if key.startswith(('rf_','tree_','gb_')):
        depth=int(params.get('max_depth',0)); kw['max_depth']=min(depth,30) if depth>0 else (3 if key.startswith('gb_') else None)
    if key.startswith('tree_'): kw['random_state']=seed
    if key=='logistic': kw.update(max_iter=2000,C=max(.0001,min(1000,float(params.get('C',1)))),random_state=seed)
    if key=='ridge': kw['alpha']=max(0.0001,min(10000,float(params.get('alpha',1))))
    if key in ('svc','svr'): kw['C']=max(.0001,min(1000,float(params.get('C',1))))
    if key=='svc': kw['probability']=True; kw['random_state']=seed
    if key.startswith('knn_'): kw['n_neighbors']=max(1,min(100,int(params.get('n_neighbors',5))))
    if key in ('kmeans','agglomerative'): kw['n_clusters']=max(2,min(30,int(params.get('n_clusters',3))))
    if key=='kmeans': kw.update(random_state=seed,n_init=10)
    if key=='dbscan': kw.update(eps=max(.001,min(100,float(params.get('eps',.5)))),min_samples=max(2,min(200,int(params.get('min_samples',5)))))
    return cls(**kw)

def split_settings(cfg,target):
    split=cfg.get('split',{})
    mode=split.get('strategy','random')
    if mode not in ('random','time','group'):
        raise ValueError('Unknown split strategy.')
    key=split.get('key') if mode!='random' else None
    if mode!='random' and (not isinstance(key,str) or not key or key==target):
        raise ValueError('Choose a split column other than the target.')
    return mode,key


def group_holdout(keys,y,fraction,seed,classification):
    # Sample whole-group orderings. Optimize counts only, never fitted scores.
    codes,levels=pd.factorize(keys,sort=True)
    if len(levels)<2:
        raise ValueError('Holdout requires at least two distinct groups.')
    sizes=np.bincount(codes)
    labels=pd.factorize(y)[0] if classification else np.zeros(len(y),dtype=int)
    totals=np.bincount(labels)
    best=None
    rng=np.random.default_rng(seed)
    for _ in range(32):
        order=rng.permutation(len(levels))
        boundary=np.abs(sizes[order].cumsum()[:-1]-fraction*len(y)).argmin()+1
        chosen=np.zeros(len(levels),dtype=bool)
        chosen[order[:boundary]]=True
        mask=chosen[codes]
        counts=np.bincount(labels[mask],minlength=len(totals))
        if (counts==0).any() or (counts==totals).any() or min(mask.sum(),(~mask).sum())<2:
            continue
        loss=abs(mask.mean()-fraction)+np.mean(np.abs(counts/totals-fraction))
        if best is None or loss<best[0]:
            best=(loss,mask)
    if best is None:
        raise ValueError('No valid group holdout found. Each class needs multiple groups. Check group sizes or change the test fraction.')
    return best[1]


def split_summary(keys,train,test,mode):
    info=dict(train=len(train),test=len(test))
    if mode!='random':
        a,b=keys.iloc[train],keys.iloc[test]
        if mode=='time':
            if a.max()>=b.min():
                raise ValueError('Training dates must precede validation dates.')
            info.update(train_range=[str(a.min()),str(a.max())],test_range=[str(b.min()),str(b.max())])
        else:
            overlap=len(set(a)&set(b))
            if overlap: raise ValueError('Group overlap detected.')
            info.update(train_groups=int(a.nunique()),test_groups=int(b.nunique()),overlap=overlap)
    return info


def require_observations(X,scope='Training'):
    empty=list(X.columns[X.isna().all()])
    if empty:
        raise ValueError(f'{scope}: no usable training values for {", ".join(empty)[:160]}. Exclude in Select features or add earlier history.')


def validate_training_folds(X,folds):
    for i,(train,_) in enumerate(folds,1):
        require_observations(X.iloc[train],f'Fold {i}')


def validation_folds(plan,y,k):
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
    mode,keys,seed=plan['strategy'],plan['keys'],plan['seed']
    cls=plan['task']=='classification'
    if not 2<=k<=5 or len(y)<k:
        raise ValueError('Use 2–5 folds with enough training rows.')
    if mode=='time':
        days=np.sort(keys.unique())
        if len(days)<=k:
            raise ValueError(f'Need at least {k+1} training days for {k} expanding folds.')
        blocks=np.array_split(days,k+1)
        folds=[(np.flatnonzero(keys<dayset[0]),np.flatnonzero(keys.isin(dayset))) for dayset in blocks[1:]]
    elif mode=='group':
        if keys.nunique()<k:
            raise ValueError(f'Need at least {k} distinct training groups. Reduce folds.')
        cv=StratifiedGroupKFold(k) if cls else GroupKFold(k)
        folds=list(cv.split(y,y,keys))
    else:
        cv=(StratifiedKFold if cls else KFold)(k,shuffle=True,random_state=seed)
        folds=list(cv.split(y,y))
    reports=[]
    classes=set(y) if cls else None
    for i,(a,b) in enumerate(folds,1):
        if not len(b) or len(a)<2:
            raise ValueError(f'Fold {i} has insufficient observations. Reduce folds or add data.')
        if cls and (set(y.iloc[a])!=classes or set(y.iloc[b])!=classes):
            raise ValueError(f'Fold {i} lacks a class. Reduce folds or add examples across periods or groups.')
        reports.append(split_summary(keys,a,b,mode))
    return folds,reports


def supervised_split(df,X,target,task,cfg,seed,test_size):
    if 'split' not in cfg: raise ValueError('Add a Train/Test Split before a supervised Model.')
    mode,key=split_settings(cfg,target)
    y=df[target]
    if task=='regression':
        y=numeric_values(y)
        if not np.isfinite(y).all(): raise ValueError('Regression requires a numeric target.')
        stratify=None
    else:
        y=y.astype(str)
        if y.nunique()<2 or y.nunique()>40: raise ValueError('Classification requires 2–40 target classes.')
        if y.value_counts().min()<2: raise ValueError('Each target class needs at least two rows.')
        stratify=y
    keys=None
    if mode=='random':
        try:
            tr,te=train_test_split(np.arange(len(df)),test_size=test_size,random_state=seed,stratify=stratify)
        except ValueError as e:
            raise ValueError('Cannot split this dataset: '+str(e))
    else:
        if key not in df or df[key].isna().any():
            raise ValueError('Split key is absent or missing. Filter missing rows before splitting.')
        keys=df[key].astype(str)
        if mode=='group' and keys.ne(keys.str.strip()).any():
            raise ValueError('Group codes contain surrounding spaces. Review or trim the split key explicitly.')
        keys=keys.str.strip()
        if keys.eq('').any(): raise ValueError('Empty split keys are not allowed.')
        if mode=='time':
            parsed=pd.to_datetime(keys,format='ISO8601',errors='coerce',utc=True)
            if parsed.isna().any() or not keys.str.match(r'^\d{4}-\d{2}-\d{2}(?:[Tt ].*)?$').all():
                raise ValueError('Use ISO dates or timestamps (YYYY-MM-DD), or parse dates in Data Cleaning.')
            keys=parsed.dt.strftime('%Y-%m-%d')
            counts=keys.value_counts().sort_index()
            if len(counts)<2: raise ValueError('Need at least two distinct UTC days.')
            ends=counts.cumsum().iloc[:-1]
            day=(ends-(1-test_size)*len(y)).abs().idxmin()
            mask=keys>day
        else:
            mask=group_holdout(keys,y,test_size,seed,task=='classification')
        tr,te=np.flatnonzero(~mask),np.flatnonzero(mask)
        if mode=='time':
            tr=tr[np.argsort(keys.iloc[tr].to_numpy(),kind='stable')]
            te=te[np.argsort(keys.iloc[te].to_numpy(),kind='stable')]
    if min(len(tr),len(te))<2:
        raise ValueError('Holdout requires at least two rows per partition.')
    ytr,yte=y.iloc[tr],y.iloc[te]
    if task=='classification' and set(ytr)!=set(yte):
        raise ValueError('Each class must occur in both partitions. Check date coverage or test fraction.')
    summary=split_summary(keys,tr,te,mode)
    summary.update(strategy=mode,key=key,requested=test_size)
    if task=='classification':
        summary['classes']=[dict(label=c,train=int((ytr==c).sum()),test=int((yte==c).sum())) for c in sorted(ytr.unique())]
    plan=dict(strategy=mode,keys=None if keys is None else keys.iloc[tr],seed=seed,task=task,summary=summary)
    return X.iloc[tr],X.iloc[te],ytr,yte,plan


def decision_stats(y, scores, positive, threshold, fp_cost=1, fn_cost=1):
    """Positive when probability meets the inclusive cutoff. None = undefined."""
    truth=np.asarray(y)==positive
    alerts=np.asarray(scores)>=threshold
    tp=int((truth & alerts).sum())
    fp=int(alerts.sum())-tp
    fn=int(truth.sum())-tp
    tn=len(y)-tp-fp-fn
    return dict(threshold=threshold,tp=tp,fp=fp,fn=fn,tn=tn,alerts=tp+fp,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                cost=fp_cost*fp+fn_cost*fn)


def check_decision(d,classes):
    if not isinstance(d,dict) or len(classes)!=2 or d.get('positive') not in classes:
        raise ValueError('Choose one of two actual classes as positive.')
    for key,limit in [('threshold',1),('fp_cost',1e6),('fn_cost',1e6)]:
        if type(d.get(key)) not in (float,int) or not 0<=d[key]<=limit:
            raise ValueError(f'{key} must be between zero and {limit}.')


def probabilities(pipe,X,positive):
    if not hasattr(pipe,'predict_proba'):
        raise ValueError('This model does not supply probabilities.')
    scores=pipe.predict_proba(X)[:,list(pipe.classes_).index(positive)]
    if not np.isfinite(scores).all():
        raise ValueError('Model produced non-finite probabilities. Try another model.')
    return np.clip(scores,0,1)


def classify(pipe,X,d):
    pos=d['positive']
    neg=next(c for c in pipe.classes_ if c!=pos)
    return np.where(probabilities(pipe,X,pos)>=d['threshold'],pos,neg)

def run_pipeline(df, nodes, target=None, *, training_partition=False, fitted=None):
    cfg=parse_pipeline(nodes)
    _,source_key=split_settings(cfg,target)
    if source_key and source_key not in df: raise ValueError('Select a source column for the split.')
    original_rows=len(df)
    protected=df.attrs.get('protected',[])
    df=clean_frame(df,cfg.get('cleaner',{}).get('rules',[]),target)
    key=str(cfg['model'].get('algorithm','')); task=MODELS.get(key,(None,None))[0]
    decision=None if training_partition else cfg.get('evaluate',{}).get('decision')
    if decision is not None and task!='classification':
        raise ValueError('Clear the binary threshold before changing task.')
    if not task: raise ValueError('Choose an algorithm in Model.')
    if 'drop_duplicates' in cfg: df=df.drop_duplicates()
    before_target=len(df)
    if task!='clustering':
        if target not in df: raise ValueError('Choose a target column.')
        df=df.loc[df[target].notna()]
    mode,split_key=split_settings(cfg,target)
    if mode!='random' and task=='clustering':
        raise ValueError('Time and group holdouts require a supervised model.')
    chosen=cfg.get('select_features',{}).get('columns') or list(df.columns)
    if not isinstance(chosen,list): raise ValueError('Invalid feature selection.')
    if any(c not in df for c in chosen):
        raise ValueError('A selected feature is no longer available. Reselect inputs in Select Features.')
    excluded={target,split_key}
    if split_key and not cfg.get('select_features',{}).get('columns'):
        for rule in cfg.get('cleaner',{}).get('rules',[]):
            if rule['column']==split_key and rule['op']=='date':
                excluded.update(split_key+'_'+suffix for suffix in ('year','month','weekday'))
    features=[c for c in dict.fromkeys(chosen) if c in df and c not in excluded]
    if not features: raise ValueError('Select at least one input feature.')
    if len(df)<12: raise ValueError('At least 12 non-empty rows are required.')
    if len(df)>100000: raise ValueError('This local MVP allows up to 100,000 training rows.')
    split=cfg.get('split',{}); seed=int(split.get('seed',42)); seed=max(0,min(seed,2**32-1))
    test_size=float(split.get('test_size',.2))
    if not .1<=test_size<=.5: raise ValueError('Test fraction must be 0.1–0.5.')
    est=model_for(key,cfg['model'],seed,cfg.get('balance'))
    if task!='clustering':
        Xtr,Xte,ytr,yte,plan=supervised_split(df,df[features],target,task,cfg,seed,test_size)
        require_observations(Xtr)
    check_input_types(df,features,cfg.get('cleaner',{}).get('rules',[]))
    X=df[features].copy(); ncols=list(X.select_dtypes(include=np.number).columns); ccols=[c for c in features if c not in ncols]
    if ncols: X=X.astype({c:float for c in ncols})
    for c in ccols: X[c]=X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    if ccols and 'encode' not in cfg: raise ValueError('In Prepare, enable One-hot encode or exclude the categorical columns.')
    # Validation and model selection must not depend on categories found only in the holdout.
    fit_rows=X if task=='clustering' else X.loc[Xtr.index]
    required=fit_rows if training_partition else X
    if 'impute' not in cfg and required.isna().any().any():
        raise ValueError('In Prepare, enable Impute nulls or remove missing inputs.')
    if ccols and sum(fit_rows[c].nunique() for c in ccols)>500:
        raise ValueError('More than 500 categories across fitted inputs. In Prepare, open Select features and review ID-like columns before encoding.')
    transformers=[]
    if ncols:
        ns=[]
        if 'impute' in cfg:
            strategy=cfg['impute'].get('numeric','median')
            if strategy not in ('mean','median','most_frequent'): raise ValueError('Invalid imputation strategy.')
            ns.append(('impute',SimpleImputer(strategy=strategy,keep_empty_features=True)))
        if 'scale' in cfg:
            scaler=cfg['scale'].get('method','standard'); scales={'standard':StandardScaler,'minmax':MinMaxScaler,'robust':RobustScaler}
            if scaler not in scales: raise ValueError('Invalid scaler.')
            ns.append(('scale',scales[scaler]()))
        transformers.append(('numeric',Pipeline(ns) if ns else 'passthrough',ncols))
    if ccols:
        cs=[]
        if 'impute' in cfg: cs.append(('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)))
        cs.append(('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False)))
        transformers.append(('categorical',Pipeline(cs),ccols))
    preprocess=ColumnTransformer(transformers,verbose_feature_names_out=False,remainder='drop')
    if mode!='random' and key=='svc':
        est.set_params(probability=False)
        if decision: raise ValueError('SVC probability calibration is unavailable for structured splits.')
    model=Pipeline([('preprocess',preprocess),('model',est)])
    result={'task':task,'model':LABELS[key],'rows':len(df),'features':features,'warnings':[],'metrics':{},'plots':{}}
    result['input_types']={c:('number' if c in ncols else 'text') for c in features}
    if protected:
        result['warnings'].append(f'{len(protected)} ambiguous source column(s). Check input types and identifiers before interpreting results.')
    if len(df)!=original_rows:
        result['warnings'].append(f'Excluded {original_rows-len(df)} of {original_rows} rows: {original_rows-before_target} by cleaning or deduplication, {before_target-len(df)} missing targets.')
    if task=='clustering':
        if len(df)>15000 and key in ('dbscan','agglomerative'): raise ValueError('This cluster model is capped at 15,000 rows.')
        Z=preprocess.fit_transform(X); labels=est.fit_predict(Z)
        classes=np.unique(labels); counts=pd.Series(labels).value_counts().sort_index()
        result['metrics']={'Clusters':int(len(set(labels)-{-1})),'Noise points':int(np.sum(labels==-1))}
        mask=labels!=-1
        if 2<=len(np.unique(labels[mask]))<int(mask.sum()):
            result['metrics']['Silhouette']=silhouette_score(Z[mask],labels[mask],sample_size=min(2000,int(mask.sum())),random_state=seed)
            if len(Z[mask])<=15000: result['metrics']['Davies–Bouldin']=davies_bouldin_score(Z[mask],labels[mask])
        else: result['warnings'].append('Silhouette is undefined without at least two non-noise clusters.')
        ids=np.random.default_rng(seed).choice(len(Z),size=min(700,len(Z)),replace=False)
        coords=PCA(n_components=2,random_state=seed).fit_transform(Z[ids]) if Z.shape[1]>1 else np.column_stack([Z[ids,0],np.zeros(len(ids))])
        result['plots']['scatter']={'xlabel':'PC1','ylabel':'PC2','points':[[float(a),float(b),str(k)] for (a,b),k in zip(coords,labels[ids])]}
        result['plots']['clusters']=[{'label':f'Cluster {k}' if k!=-1 else 'Noise','count':int(v)} for k,v in counts.items()]
        result['warnings'].append('Clustering metrics describe fitted data, not held-out predictive performance.')
    else:
        Xtr,Xte=X.loc[Xtr.index],X.loc[Xte.index]
        if training_partition:
            return Xtr, ytr, preprocess, seed, len(Xte), plan
        result['split']=plan['summary']
        if mode!='random' and key=='svc':
            result['warnings'].append('SVC probabilities disabled to avoid random internal calibration.')
        if key.startswith('knn_') and est.n_neighbors>len(Xtr): raise ValueError('Neighbor count exceeds training rows.')
        if decision is not None:
            check_decision(decision,sorted(ytr.unique()))
        folds=int(cfg.get('evaluate',{}).get('cv_folds',0))
        if folds:
            folds=max(2,min(5,folds)); can=len(Xtr)>=folds and (task!='classification' or ytr.value_counts().min()>=folds)
            if can and len(Xtr)<=20000:
                cv,result['split']['validation']=validation_folds(plan,ytr,folds)
                validate_training_folds(Xtr,cv)
        model.fit(Xtr,ytr)
        if decision is not None:
            pred=classify(model,Xte,decision)
            pos=decision['positive']
            result['decision']=dict(**decision_stats(yte,probabilities(model,Xte,pos),pos,
                decision['threshold'],decision['fp_cost'],decision['fn_cost']),
                positive=pos,fp_cost=decision['fp_cost'],fn_cost=decision['fn_cost'])
        else:
            pred=model.predict(Xte)
        result.update(train_rows=len(Xtr),test_rows=len(Xte))
        if task=='classification':
            result['balance']=balance_summary(ytr,cfg.get('balance',{}).get('method','none'))
            result['metrics']={'Accuracy':accuracy_score(yte,pred),'Balanced accuracy':balanced_accuracy_score(yte,pred),
                'Precision (weighted)':precision_score(yte,pred,average='weighted',zero_division=0),
                'Recall (weighted)':recall_score(yte,pred,average='weighted',zero_division=0),
                'F1 (weighted)':f1_score(yte,pred,average='weighted',zero_division=0)}
            classes=list(est.classes_); result['plots']['confusion']={'labels':classes,'values':confusion_matrix(yte,pred,labels=classes).tolist()}
            result['plots']['report']=classification_report(yte,pred,output_dict=True,zero_division=0)
            if len(classes)==2:
                result['positive_class']=decision['positive'] if decision else classes[1]
            if len(classes)==2 and hasattr(est,'predict_proba'):
                probs=probabilities(model,Xte,result['positive_class']); biny=(yte==result['positive_class']).astype(int)
                result['metrics']['Average precision']=average_precision_score(biny,probs)
                result['metrics']['ROC AUC']=roc_auc_score(biny,probs)
                fpr,tpr,_=roc_curve(biny,probs); result['plots']['roc']={'fpr':fpr.tolist(),'tpr':tpr.tolist()}
            baseline=accuracy_score(yte,np.repeat(ytr.value_counts().idxmax(),len(yte)))
            result['metrics']['Majority baseline accuracy']=baseline
        else:
            result['metrics']={'MAE':mean_absolute_error(yte,pred),'RMSE':math.sqrt(mean_squared_error(yte,pred)),
               'R²':r2_score(yte,pred),'Mean baseline RMSE':math.sqrt(mean_squared_error(yte,np.repeat(ytr.mean(),len(yte))))}
            result['plots']['scatter']={'xlabel':'Actual','ylabel':'Predicted','points':[[float(a),float(b),'Test'] for a,b in zip(yte.iloc[:700],pred[:700])]}
            result['plots']['residuals']={'xlabel':'Predicted','ylabel':'Residual','points':[[float(b),float(a-b),'Test'] for a,b in zip(yte.iloc[:700],pred[:700])]}
        def decision_accuracy(pipe,inputs,labels):
            return accuracy_score(labels,classify(pipe,inputs,decision))
        # Permutation is measured on untouched held-out rows. It reflects raw features rather than encoded columns.
        if len(features)<=40 and len(df)<=20000:
            scoring=decision_accuracy if decision else 'accuracy' if task=='classification' else 'neg_mean_absolute_error'
            perm=permutation_importance(model,Xte,yte,n_repeats=3,random_state=seed,scoring=scoring,n_jobs=1)
            result['plots']['importance']=[{'label':c,'value':float(v)} for c,v in sorted(zip(features,perm.importances_mean),key=lambda z:z[1],reverse=True)]
        else:
            result['warnings'].append('Permutation importance requires at most 40 features and 20,000 rows.')
        if folds:
            if can and len(Xtr)<=20000:
                score=cross_val_score(model,Xtr,ytr,cv=cv,scoring=decision_accuracy if decision else 'accuracy' if task=='classification' else 'neg_mean_absolute_error',n_jobs=1,error_score='raise')
                result['warnings'].append(f'{folds}-fold development CV may be optimistic after model or threshold selection. Use a fresh holdout for final evaluation.')
                if task=='regression': score=-score
                result['metrics']['CV accuracy' if task=='classification' else 'CV MAE']=float(score.mean())
                result['metrics']['CV std']=float(score.std())
            else: result['warnings'].append('Cross-validation skipped: too few examples per fold or dataset above 20k rows.')
        result['warnings'].append('All preprocessing is fitted on training data only. Tune settings with CV, not repeatedly against the holdout.')
    if fitted is not None and task!="clustering":
        fitted.update(model=model, train=Xtr, numeric=ncols, task=task, decision=decision, cfg=cfg)
    return clean(result)


def csv_tokens(raw):
    """Validate record widths before pandas can infer a hidden index."""
    import csv
    import io
    text=raw.decode('utf-8-sig')
    first=next((s for s in io.StringIO(text) if s.strip()),'')
    if not first:
        raise ValueError('Empty CSV. Include column names and data.')
    try:
        delimiter=csv.Sniffer().sniff(first,delimiters=',;\t|').delimiter
    except csv.Error:
        delimiter=','
    records=csv.reader(io.StringIO(text,newline=''),delimiter=delimiter,strict=True)
    header=next((r for r in records if r),[])
    if not header or any(not k.strip() for k in header) or len(set(header))!=len(header):
        raise ValueError('Use unique, non-empty column names.')
    if len(header)>200:
        raise ValueError('Limit: 200 columns.')
    def rows():
        count=0
        for row in records:
            if not row:  # physical blank line, distinct from a quoted empty cell
                continue
            if len(row)!=len(header):
                raise ValueError(f'Line {records.line_num}: expected {len(header)} fields, found {len(row)}. Use empty fields for missing values.')
            count+=1
            if count>100000:
                raise ValueError('Limit: 100,000 rows.')
            yield [v if v else np.nan for v in row]
    return pd.DataFrame(rows(),columns=header,dtype=object)


def numeric_values(values):
    """Reject silent decimal rounding to zero, including inside replayed cleaning."""
    parsed=pd.to_numeric(values,errors='coerce')
    if not pd.api.types.is_numeric_dtype(values):
        for v in values[parsed.eq(0)].unique():
            check_underflow(v,rounded_to_zero=True)
    return parsed


def check_underflow(value,rounded_to_zero=False):
    import re
    text=str(value).strip()
    if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',text):
        if (rounded_to_zero or float(text)==0) and re.search('[1-9]',text.lower().split('e')[0]):
            raise ValueError('Nonzero number too small to represent. Rescale before import.')


def read_source(raw):
    frame=csv_tokens(raw)
    protected=[]
    for col,series in frame.items():
        values=series.dropna()
        if values.empty:
            protected.append(col)
            continue
        parsed=numeric_values(values)
        numeric=np.isfinite(parsed)
        if not numeric.any():
            continue
        if (not numeric.all() or values.str.contains(r'^\s|\s$|^[+-]?0[0-9]').any()
                or (parsed.astype(float).abs()>=2**53).any() or parsed.nunique()!=values.nunique()):
            protected.append(col)
            continue
        frame[col]=parsed.reindex(frame.index)
    # Immutable bytes are shared with the download cache, never embedded in reports.
    frame.attrs.update(protected=protected,csv_source=raw)
    return frame


def lexical_inputs(source,rules,target=None):
    """Apply text operations and label handling to the original tokens, even on numeric-only files."""
    raw=source.attrs.get('csv_source')
    if raw is None:
        return source
    names={target}
    for r in rules:
        if isinstance(r,dict) and isinstance(r.get('column'),str) and (
                r.get('op') in ('text','trim','lower','upper','date','missing_token','number')
                or r.get('kind')=='text' and r.get('op') in ('eq','ne')):
            names.add(r['column'])
    restore=[c for c in source if c in names and pd.api.types.is_numeric_dtype(source[c])]
    if not restore:
        return source
    tokens=csv_tokens(raw)
    result=source.copy()
    for c in restore:
        result[c]=tokens.loc[source.index,c]
    return result


def check_input_types(df,features,rules):
    confirmed={r['column'] for r in rules if r['op'] in ('number','text','date')}
    unresolved=[c for c in df.attrs.get('protected',[]) if c in features and c not in confirmed]
    if unresolved:
        raise ValueError('Check mixed values or codes in '+', '.join(unresolved)[:180]+
                         '. In Data Cleaning choose To text for codes or To number for measurements. Preview missing values before running.')
