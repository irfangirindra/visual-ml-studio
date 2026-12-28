"""Local supervised selection. Only training rows reach the CV loop."""
import hashlib
from copy import deepcopy
from recommendation import recommend
from time import perf_counter
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from mlcore import validation_folds, validate_training_folds
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from mlcore import WEIGHTED, LABELS, MODELS, model_for, parse_pipeline, run_pipeline


def presets(key):
    if key.startswith('rf_'):
        return [dict(n_estimators=60, max_depth=d) for d in (0, 6)]
    if key.startswith('gb_'):
        return [dict(n_estimators=40, max_depth=d) for d in (2, 3)]
    if key.startswith('tree_'):
        return [dict(max_depth=d) for d in (0, 5)]
    if key.startswith('knn_'):
        return [dict(n_neighbors=n) for n in (5, 3)]
    if key in ('logistic', 'svc', 'svr'):
        return [dict(C=c) for c in (1, 10)]
    if key == 'ridge':
        return [dict(alpha=a) for a in (1, 10)]
    return [{}]


def benchmark(df, name, payload):
    task, keys = payload.get('task'), payload.get('algorithms')
    k, search = payload.get('folds'), payload.get('search')
    if task not in ('classification', 'regression'):
        raise ValueError('Use Workflow for clustering. Lab supports supervised tasks only.')
    if not isinstance(keys, list) or not 1 <= len(keys) <= 5 or any(
            not isinstance(a, str) or a not in MODELS or MODELS[a][0] != task
            for a in keys) or len(set(keys)) != len(keys):
        raise ValueError('Choose 1–5 different models for the selected task.')
    if type(k) is not int or not 2 <= k <= 5 or type(search) is not bool:
        raise ValueError('Select 2–5 folds and a valid search preset.')
    if len(df) > 5000 or df.size > 250000:
        raise ValueError('Lab limit is 5,000 rows and 250,000 cells. Use a smaller CSV.')
    nodes = deepcopy(payload.get('nodes'))
    target = payload.get('target')
    balance=parse_pipeline(nodes).get('balance')
    if balance and balance['method']=='balanced' and any(k not in WEIGHTED for k in keys):
        raise ValueError('Balanced weights require Logistic Regression, Random Forest, Decision Tree or SVC. Deselect other models.')
    model = next(n for n in nodes if n['type'] == 'model')
    model['params'] = dict(algorithm=keys[0])
    X, y, prep, seed, held, plan = run_pipeline(df, nodes, target, training_partition=True)
    classification = task == 'classification'
    if classification and y.value_counts().min() < k:
        raise ValueError(f'Rarest class has {y.value_counts().min()} training rows. Reduce folds or add data.')
    if not classification and not np.isfinite(y).all():
        raise ValueError('Regression targets must be finite.')
    folds,reports=validation_folds(plan,y,k)
    validate_training_folds(X,folds)
    options = ['Accuracy','Weighted F1','Macro precision','Macro recall'] if classification else ['RMSE','MAE']
    primary = payload.get('metric', options[0])
    if primary not in options:
        raise ValueError('Invalid ranking metric.')
    metrics = [primary, next(m for m in reversed(options[:2]) if m != primary)]
    rows, errors = [], []
    deadline = perf_counter() + 60
    with threadpool_limits(limits=1):
        for key in keys:
            for params in presets(key)[:2 if search else 1]:
                scores, diagnostics, seconds = [], [], 0.
                try:
                    for train, valid in folds:
                        if perf_counter() >= deadline:
                            raise TimeoutError('60 s budget reached. Use fewer models or folds.')
                        estimator=model_for(key, params, seed, balance)
                        if plan['strategy']!='random' and key=='svc':
                            estimator.set_params(probability=False)
                        pipe = Pipeline([('prep', clone(prep)), ('model', estimator)])
                        start = perf_counter()
                        pipe.fit(X.iloc[train], y.iloc[train])
                        seconds += perf_counter() - start
                        pred, truth = pipe.predict(X.iloc[valid]), y.iloc[valid]
                        if classification:
                            values = {'Accuracy':accuracy_score(truth,pred),
                                      'Weighted F1':f1_score(truth,pred,average='weighted',zero_division=0),
                                      'Macro precision':precision_score(truth,pred,average='macro',zero_division=0),
                                      'Macro recall':recall_score(truth,pred,average='macro',zero_division=0)}
                        else:
                            values = {'RMSE':np.sqrt(mean_squared_error(truth,pred)),
                                      'MAE':mean_absolute_error(truth,pred)}
                        if classification:
                            diagnostics.append([values['Macro precision'],values['Macro recall']])
                        scores.append([values[m] for m in metrics])
                    if not np.isfinite(scores).all():
                        raise ValueError('Non-finite metric.')
                    mean, std = np.mean(scores, axis=0), np.std(scores, axis=0)
                    if not np.isfinite([mean, std]).all():
                        raise ValueError('Non-finite aggregate metric.')
                    rows.append(dict(label=LABELS[key], algorithm=key, params=params, fit_seconds=seconds,
                                     mean=mean.tolist(), std=std.tolist(),
                                     scores=np.asarray(scores).tolist()))
                    if classification:
                        rows[-1]['macro']=dict(zip(('precision','recall'),np.mean(diagnostics,axis=0).tolist()))
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    errors.append(f'{LABELS[key]} {params} — {str(exc)[:160]}')
    if not rows:
        raise ValueError('No successful candidates. ' + errors[0])
    rows.sort(key=lambda r: r['mean'][0], reverse=classification)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()
    return dict(recommendation=recommend(rows, primary, k, len(errors)),
                split=plan["summary"],validation=reports,dataset=name, data_hash=fingerprint, columns=list(df.columns), sklearn=sklearn.__version__,
                workflow=payload['nodes'], target=target, task=task, algorithms=keys, search=search,
                seed=seed, folds=k, train=len(X), holdout=held, metrics=metrics, higher=classification,
                balance=balance and balance["method"], candidates=rows, errors=errors)
