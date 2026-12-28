import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from test_studio import nodes
from app import app,active
from scipy.stats import ks_2samp

class Stability(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        x=np.arange(400)%10
        self.df=pd.DataFrame(dict(age=x,plan=np.where(x%2,'A','B'),target=np.where(x>4,'Left','Stay')))

    def start(self,key):
        if key=='ridge':self.df.target=self.df.age*3
        uid=self.c.post('/api/upload',files={'file':('d.csv',self.df.to_csv(index=False))}).json()['id']
        self.w=dict(dataset=uid,nodes=nodes(key),target='target')
        r=self.c.post('/api/run',json=self.w)
        self.handle=r.headers['X-Prediction-Handle']

    def recent(self,df):
        with patch('sklearn.pipeline.Pipeline.fit',side_effect=AssertionError):
            r=self.c.post('/api/predict',json=dict(workflow=self.w,handle=self.handle,recent=df.to_csv(index=False)))
        self.assertEqual(200,r.status_code,r.text[:120])
        return r.json()

    def test_unlabeled(self):
        self.start('logistic')
        same=self.recent(self.df.drop(columns='target'))
        self.assertTrue(all(f['action']=='No drift flag' for f in same['features']))
        self.assertFalse(same['metrics'])
        df=self.df.drop(columns='target').assign(age=200,plan='private-new')
        d=self.recent(df)
        self.assertFalse(d['metrics'])
        self.assertEqual(d['features'][0]['distance'],1)
        self.assertEqual(d['features'][1]['unseen'],1)
        self.assertNotIn('private-new',str(d))
        self.assertIn('schema',self.recent(self.df.drop(columns='age'))['reason'])
        self.assertNotIn('distance',self.recent(df.head(10))['features'][0])

    def test_relevance(self):
        self.start('logistic')
        d=self.recent(self.df.assign(target=self.df.target[::-1].values))
        self.assertAlmostEqual(d["features"][0]["distance"],ks_2samp(active[self.handle]["reference"].age,self.df.age).statistic)
        self.assertEqual(d['features'][0]['action'],'Re-evaluate')
        self.assertEqual(d['metrics'][0][2],0)
        self.assertIn('labels',self.recent(self.df.assign(target='Other'))['reason'])

    def test_regression(self):
        self.start('ridge')
        d=self.recent(self.df.assign(target=self.df.target+10))
        self.assertEqual(d['metrics'][0][0],'MAE')
        pred=active[self.handle]["model"].predict(self.df[["age","plan"]])
        self.assertAlmostEqual(d["metrics"][0][2],np.abs(pred-self.df.target-10).mean())

    def test_policy(self):
        self.start('logistic')
        sig=self.c.post('/api/threshold',json=self.w).json()['signature']
        self.w['nodes'][-1]['params']['decision']=dict(signature=sig,positive='Left',threshold=0,fp_cost=1,fn_cost=1)
        self.handle=self.c.post('/api/run',json=self.w).headers['X-Prediction-Handle']
        d=self.recent(self.df)
        self.assertEqual(d['metrics'][0][2],.5)
        self.assertEqual(d['features'][0]['current'],0)
