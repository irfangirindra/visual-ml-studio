import unittest
from unittest.mock import patch
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from test_studio import nodes
from mlcore import run_pipeline, validation_folds, model_for
from experiment import benchmark
from threshold import validate
from fastapi.testclient import TestClient
from app import app


class BalanceTests(unittest.TestCase):
    def setUp(self):
        i=np.arange(400)
        self.df=pd.DataFrame(dict(day=pd.date_range('2022-01-01',periods=400).astype(str),
            account=i//10,x=i%23,flag=np.where((i%10==0)|((i>200)&(i%10==3)),'Left','Stayed')))

    def config(self,mode='random',key='logistic'):
        ns=nodes(key)
        ns.insert(2,dict(type='select_features',params=dict(columns=['x'])))
        ns[-3]['params']=dict(seed=42,test_size=.2,strategy=mode,key={'time':'day','group':'account','random':''}[mode])
        ns.insert(-2,dict(type='balance',params=dict(method='balanced')))
        return dict(nodes=ns,target='flag')

    def test_fit_boundaries(self):
        orig=LogisticRegression.fit
        for mode in ['random','group','time']:
            cfg=self.config(mode)
            X,y,_,_,_,plan=run_pipeline(self.df,**cfg,training_partition=True)
            seen=[]
            def track(est,features,labels,**kw):
                self.assertEqual(est.class_weight,'balanced')
                seen.append(tuple(labels.index))
                return orig(est,features,labels,**kw)
            with patch.object(LogisticRegression,'fit',track):
                report=benchmark(self.df,'data',dict(cfg,algorithms=['logistic'],task='classification',search=False,folds=3))
                self.assertEqual(report['balance'],'balanced')
                self.assertEqual(seen,[tuple(y.iloc[a].index) for a,b in validation_folds(plan,y,3)[0]])
                seen.clear()
                result=validate(self.df,cfg)
                self.assertEqual(seen,[tuple(y.iloc[a].index) for a,b in validation_folds(plan,y,result['folds'])[0]])
                seen.clear()
                r=run_pipeline(self.df,**cfg)
                self.assertEqual(seen,[tuple(X.index)])
                for row in r['balance']['classes']:
                    self.assertEqual(row['count'],(y==row['label']).sum())
                    self.assertAlmostEqual(row['weight']*row['count'],len(y)/2)
                self.assertEqual(r['test_rows'],len(self.df)-len(y))

    def test_support_and_none(self):
        for key in ['logistic','tree_classifier','rf_classifier','svc']:
            self.assertEqual(model_for(key,{},42,dict(method='balanced')).class_weight,'balanced')
        for key in ['knn_classifier','gb_classifier','naive_bayes','ridge','kmeans']:
            with self.assertRaisesRegex(ValueError,'classification only|Balanced weights'):
                run_pipeline(self.df,**self.config(key=key))
        with self.assertRaisesRegex(ValueError,'Balanced weights'):
            benchmark(self.df,'data',dict(self.config(),algorithms=['logistic','knn_classifier'],task='classification',search=False,folds=3))
        cfg=self.config()
        cfg['nodes'][-3]['params']['method']='none'
        baseline=run_pipeline(self.df,**cfg)
        cfg['nodes'].pop(-3)
        self.assertEqual(baseline,run_pipeline(self.df,**cfg))

    def test_roundtrip_prediction_and_ap(self):
        c=TestClient(app)
        raw=self.df.to_csv(index=False)
        key=c.post('/api/upload',files={'file':('d.csv',raw,'text/csv')}).json()['id']
        cfg=dict(self.config(),dataset=key)
        cfg['nodes'][-2]['params'].update(n_estimators=100,max_depth=0,C=1,alpha=1,n_neighbors=5,n_clusters=3,eps=.5,min_samples=5)
        for n in cfg['nodes']:
            n['params'].update(dict(impute=dict(numeric='median'),scale=dict(method='standard'),evaluate=dict(cv_folds=0)).get(n['type'],{}))
        d=c.post('/api/threshold',json=cfg).json()
        cfg['nodes'][-1]['params']['decision']=dict(signature=d['signature'],positive='Left',threshold=.45,fn_cost=4,fp_cost=1)
        doc=c.post('/api/project/save',json=dict(cfg,lab=None,history=[])).json()
        restored=c.post('/api/project/open/'+key,json=doc).json()
        self.assertEqual(restored['nodes'],cfg['nodes'])
        response=c.post('/api/run',json=cfg)
        r=response.json()
        self.assertEqual(r['balance'],c.post('/api/balance',json=cfg).json())
        fitted={}
        run_pipeline(self.df,cfg['nodes'],'flag',fitted=fitted)
        test=self.df.drop(fitted['train'].index)
        proba=fitted['model'].predict_proba(test[['x']])[:,0]
        self.assertAlmostEqual(r['metrics']['Average precision'],average_precision_score(test.flag=='Left',proba))
        request=dict(handle=response.headers['X-Prediction-Handle'],workflow=cfg)
        rec=c.post('/api/predict',json=request).json()
        self.assertEqual(rec['baseline']['value'],'Left' if rec['baseline']['probabilities'][0]>=.45 else 'Stayed')
        stale=deepcopy(request)
        stale['workflow']['nodes'][-3]['params']['method']='none'
        self.assertEqual(c.post('/api/predict',json=stale).status_code,409)
        nb=c.post('/api/notebook',json=cfg).json()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'dataset.csv'
            path.write_text(raw)
            ns={}
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    exec(''.join(cell['source']).replace("'dataset.csv'",repr(str(path))),ns)
            self.assertEqual(ns['results'],r)
