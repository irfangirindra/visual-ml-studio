import unittest
from unittest.mock import patch
import pandas as pd
from fastapi.testclient import TestClient
from app import app
from experiment import benchmark
from threshold import validate
from test_schema_contract import config, temporal
from mlcore import read_source,run_pipeline,validation_folds


class Isolation(unittest.TestCase):
    def frame(self,end):
        df=read_source(temporal('9'))
        df['cold']=None
        df.loc[99,'cold']=end
        return read_source(df.to_csv(index=False).encode())

    def test_future_only(self):
        for end in ('1','A'):
            df=self.frame(end)
            with patch('sklearn.pipeline.Pipeline.fit',side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError,'Training: .*cold.*Exclude'):
                    run_pipeline(df,config('svr'),'y')
            ns=config('svr')
            ns.insert(2,dict(type='select_features',params=dict(columns=['x'])))
            self.assertAlmostEqual(run_pipeline(df,ns,'y')['metrics']['CV MAE'],.17122292847,places=6)

    def test_fold_guard(self):
        for strategy in ('time','group'):
            ns=config('logistic')
            ns[-3]['params']['strategy']=strategy
            df=read_source(temporal('9',True))
            X,y,_,_,_,plan=run_pipeline(df,ns,'y',training_partition=True)
            folds,_=validation_folds(plan,y,3)
            df['cold']=1.
            df.loc[X.index[folds[0][0]],'cold']=float('nan')
            w=dict(nodes=ns,target='y',folds=3,algorithms=['logistic'],search=False,task='classification')
            with patch('sklearn.pipeline.Pipeline.fit',side_effect=AssertionError):
                for fn in (lambda:run_pipeline(df,ns,'y'),lambda:benchmark(df,'test',w)):
                    with self.assertRaisesRegex(ValueError,'Fold 1: .*cold'):
                        fn()
                if strategy=='time':
                    with self.assertRaisesRegex(ValueError,'Fold 1: .*cold'):
                        validate(df,w)

    def test_score_contract(self):
        c=TestClient(app)
        for end,op in [('9',None),('9.5',None),('9','number')]:
            key=c.post('/api/upload',files={'file':('data.csv',temporal(end))}).json()['id']
            w=dict(dataset=key,nodes=config('linear',op),target='y')
            run=c.post('/api/run',json=w)
            p=dict(workflow=w,handle=run.headers['X-Prediction-Handle'])
            for value in ['3.5','1_2',' 001','001','1e-400','3 ','3e-1','']:
                results=[]
                for body in [dict(values={'x':value}),dict(csv=f'x\n"{value}"\n'),
                             dict(recent='x,y\n'+f'{value},1\n'*100)]:
                    r=c.post('/api/predict',json=dict(p,**body))
                    results.append(r.status_code)
                self.assertEqual(results,[200 if value in ('3.5','3e-1','') else 400]*3,(value,end,op,r.text[:160]))
