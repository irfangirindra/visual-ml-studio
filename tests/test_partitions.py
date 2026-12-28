import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from app import app
from mlcore import run_pipeline,validation_folds
from experiment import benchmark
from threshold import validate
from review import inspect_features
from test_studio import nodes


class SplitTests(unittest.TestCase):
    def setUp(self):
        i=np.arange(240)
        self.df=pd.DataFrame(dict(day=pd.date_range('2025-01-01',periods=240,freq='6h').astype(str),
            client=['G%02d'%(v//4) for v in i],spend=i%19,flag=np.where(i%2,'Y','N')))
        self.df=self.df.sample(frac=1,random_state=7).reset_index(drop=True)

    def config(self,mode='time',algo='logistic'):
        ns=nodes(algo,cv=3)
        ns.insert(2,dict(type='select_features',params=dict(columns=['spend'])))
        ns[-3]['params']=dict(strategy=mode,key='day' if mode=='time' else 'client',test_size=.21,seed=7)
        return dict(nodes=ns,target='flag',algorithms=['logistic','tree_classifier'],
                    folds=3,search=False,task='classification')

    def test_boundaries_and_comparability(self):
        for mode in ['time','group']:
            cfg=self.config(mode)
            X,y,_,_,_,plan=run_pipeline(self.df,cfg['nodes'],'flag',training_partition=True)
            col=plan['summary']['key']
            keys=self.df[col].str.slice(0,10) if mode=='time' else self.df[col]
            held=self.df.index.difference(X.index)
            self.assertTrue(set(keys.loc[X.index]).isdisjoint(keys.loc[held]))
            if mode=='time': self.assertLess(keys.loc[X.index].max(),keys.loc[held].min())
            folds,reports=validation_folds(plan,y,3)
            for a,b in folds:
                left,right=keys.loc[X.index[a]],keys.loc[X.index[b]]
                self.assertTrue(set(left).isdisjoint(right))
                if mode=='time': self.assertLess(left.max(),right.min())
            seen=[]
            orig=ColumnTransformer.fit_transform
            def track(obj,X,y=None,**kw):
                seen.append(list(X.index))
                return orig(obj,X,y,**kw)
            with patch.object(ColumnTransformer,'fit_transform',track):
                lab=benchmark(self.df,'x',cfg)
            self.assertEqual(seen,[list(X.index[a]) for a,b in folds]*2)
            final=run_pipeline(self.df,cfg['nodes'],'flag')
            self.assertEqual(final['split']['validation'],reports)
            self.assertEqual(lab['validation'],reports)
            review=inspect_features(self.df,cfg['nodes'],'flag')
            self.assertEqual(lab['split'],review['split'])
            self.assertNotIn(col,[x['name'] for x in review['items']])

    def test_oof_coverage_and_holdout_independence(self):
        for mode in ['time','group']:
            cfg=self.config(mode)
            X,_,_,_,_,plan=run_pipeline(self.df,cfg['nodes'],'flag',training_partition=True)
            out=validate(self.df,cfg)
            self.assertEqual(out['split'],plan['summary'])
            self.assertEqual(out['covered'],sum(x['test'] for x in out['validation']))
            self.assertEqual(sum(p['support'] for p in out['policies']),out['covered'])
            self.assertEqual(out['covered'],len(X)-(out['validation'][0]['train'] if mode=='time' else 0))
            changed=self.df.copy()
            changed.loc[~self.df.index.isin(X.index),'spend']=1e7
            self.assertEqual(out,validate(changed,cfg))
            self.assertEqual(inspect_features(self.df,cfg['nodes'],'flag'),inspect_features(changed,cfg['nodes'],'flag'))

    def test_key_exclusion_and_dates(self):
        ns=self.config()['nodes']
        ns.pop(2)
        ns.insert(2,dict(type='cleaner',params=dict(rules=[dict(op='date',column='day',format='%Y-%m-%d')])))
        df=self.df.assign(day=self.df.day.str[:10]).drop(columns='client')
        from prediction import session
        fit={}
        self.assertEqual(run_pipeline(df,ns,'flag',fitted=fit)['features'],['spend'])
        self.assertEqual(session(df,{'target':'flag'},fit)['raw'],['spend'])
        ns.insert(3,dict(type='select_features',params=dict(columns=['day','day_month','spend'])))
        fit={}
        self.assertEqual(run_pipeline(df,ns,'flag',fitted=fit)['features'],['day_month','spend'])
        self.assertEqual(session(df,{'target':'flag'},fit)['raw'],['day','spend'])
        ns=self.config('group')['nodes']
        ns.pop(2)
        self.assertEqual(run_pipeline(self.df.drop(columns='day'),ns,'flag')['features'],['spend'])

    def test_rejected(self):
        for mode,col,value in [('time','day','2025-02-30'),('time','day',None),('group','client','  ')]:
            bad=self.df.copy()
            bad.loc[0,col]=value
            with self.assertRaises(ValueError):run_pipeline(bad,self.config(mode)['nodes'],'flag')
        with self.assertRaises(ValueError):run_pipeline(self.df.assign(client=self.df.flag),self.config('group')['nodes'],'flag')
        with self.assertRaises(ValueError):run_pipeline(self.df.assign(day='2026-01-01'),self.config()['nodes'],'flag')
        cfg=self.config()
        cfg['nodes'][-3]['params']['key']='flag'
        with self.assertRaises(ValueError):validate(self.df,cfg)
        with self.assertRaisesRegex(ValueError,'calibration'):validate(self.df,self.config('time','svc'))

    def test_api_and_notebook(self):
        c=TestClient(app)
        for mode in ['time','group']:
            cfg=self.config(mode,'ridge')
            df=self.df.assign(flag=np.arange(len(self.df))%23)
            key=c.post('/api/upload',files={'file':('data.csv',df.to_csv(index=False),'text/csv')}).json()['id']
            payload=dict(dataset=key,nodes=cfg['nodes'],target='flag')
            preview=c.post('/api/split-preview',json=payload).json()
            r=c.post('/api/run',json=payload)
            self.assertEqual(r.status_code,200,r.text[:200])
            self.assertEqual(preview,r.json()['split'])
            response=c.post('/api/predict',json=dict(workflow=payload,handle=r.headers['X-Prediction-Handle']))
            self.assertEqual([x['name'] for x in response.json()['fields']],['spend'])
            nb=c.post('/api/notebook',json=payload).json()
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'dataset.csv'
                path.write_bytes(c.get('/api/dataset/'+key+'/csv').content)
                ns={}
                for cell in nb['cells']:
                    if cell['cell_type']=='code':
                        exec(''.join(cell['source']).replace("'dataset.csv'",repr(str(path))),ns)
                self.assertEqual(ns['results'],r.json())
