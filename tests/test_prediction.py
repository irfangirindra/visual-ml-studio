import unittest
from copy import deepcopy
from unittest.mock import patch
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from app import app,active
from test_studio import nodes


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        self.df=pd.DataFrame(dict(x=range(80),tier=['A','B']*40,
                                  status=['Churn' if i%4==0 else 'Stay' for i in range(80)]))
        self.setup(self.df)

    def setup(self,df,algo='logistic'):
        key=self.c.post('/api/upload',files={'file':('input.csv',df.to_csv(index=False),'text/csv')}).json()['id']
        self.p=dict(dataset=key,target='status',nodes=nodes(algo))

    def fit(self):
        response=self.c.post('/api/run',json=self.p)
        self.assertEqual(response.status_code,200,response.text[:200])
        self.token=response.headers['x-prediction-handle']
        return response.json()

    def score(self,code=200,**opts):
        r=self.c.post('/api/predict',json=dict(handle=self.token,workflow=self.p,**opts))
        self.assertEqual(r.status_code,code,r.text[:200])
        return r.json()

    def test_threshold_no_refit(self):
        stamp=self.c.post('/api/threshold',json=self.p).json()['signature']
        self.p['nodes'][-1]['params']['decision']=dict(signature=stamp,positive='Churn',threshold=.1,fp_cost=1,fn_cost=5)
        result=self.fit()
        train,test=train_test_split(self.df.index,test_size=.2,random_state=42,stratify=self.df.status)
        with patch.object(Pipeline,'fit',side_effect=AssertionError('refit')):
            batch=self.score(csv=self.df.iloc[test,:2].to_csv(index=False))
            pred=batch['rows']
            self.assertEqual(sum(r['value']=='Churn' for r in pred),result['decision']['alerts'])
            self.assertTrue(all((r['value']=='Churn')==(r['probabilities'][0]>=.1) for r in pred))
            r=self.score(index=1,vary='x',values=dict(x=56,tier='B'))
            self.assertEqual(r['classes'],['Churn','Stay'])
            self.assertNotEqual(r['baseline'],r['current'])
            for probe in r['probes']:
                self.assertIn(int(probe['input']),train)
                check=self.score(index=1,values=dict(x=probe['input'],tier='B'))
                np.testing.assert_allclose(probe['probabilities'],check['current']['probabilities'])
        self.p['nodes'][-1]['params']['decision']['threshold']=.9
        self.score(409)

    def test_schema_and_batch(self):
        self.fit()
        for bad in [dict(x=3),dict(tier='A',x='abc'),dict(tier='B',x='NaN'),
                    dict(x=1,tier='A',status='Stay')]:
            self.score(400,values=bad)
        for csv in ['x\n1','tier,x,x\nA,2,3','x,tier\n12,Z\nnull,B','x,tier\n'+'2,A\n'*10001]:
            self.score(400,csv=csv)
        r=self.score(values=dict(x=None,tier='new'))
        self.assertEqual(len(r['warnings']),2)
        self.assertIn('outside',self.score(values=dict(x=999,tier='A'))['warnings'][0])
        self.p['nodes']=[n for n in self.p['nodes'] if n['type']!='impute']
        self.fit()
        self.score(400,values=dict(x=None,tier='A'))

    def test_cleaning_and_dates(self):
        df=self.df.copy()
        df['start']=['2023-03-31','2024-02-10']*40
        self.setup(df)
        self.p['nodes'].insert(2,dict(type='cleaner',params=dict(rules=[
            dict(column='x',op='gt',kind='number',value='4'),
            dict(column='start',op='date',format='%Y-%m-%d')])))
        self.p['nodes'].insert(3,dict(type='select_features',params=dict(columns=['start_year'])))
        self.fit()
        self.assertIn('excluded',self.score(400,index=1)['detail'])
        r=self.score(index=7,values=dict(x='8',start='2024-02-10'))
        self.assertNotEqual(r['current'],r['baseline'])
        self.assertEqual([f['name'] for f in r['fields']],['x','start'])
        self.assertTrue(self.score(index=7,values=dict(x=10,start='invalid'))['warnings'])
        self.score(400,index=7,values=dict(x=2,start='2024-01-01'))

    def test_regression_and_stale(self):
        self.setup(self.df.assign(status=self.df.x*2),'linear')
        self.fit()
        r=self.score(index=2,values=dict(x=8,tier='A'))
        self.assertAlmostEqual(r['baseline']['value'],2)
        self.assertAlmostEqual(r['current']['value'],16)
        original=deepcopy(self.p)
        self.p['target']='x'
        self.score(409)
        self.p=original
        self.c.post('/api/run',json=self.p)
        self.score(409)
        self.assertEqual(len(active),1)

    def test_multiclass_and_cluster(self):
        key=self.c.post('/api/sample/iris').json()['id']
        self.p=dict(dataset=key,target='target',nodes=nodes('tree_classifier'))
        self.fit()
        self.assertEqual(len(self.score()['current']['probabilities']),3)
        self.p['nodes']=nodes('kmeans')
        result=self.c.post('/api/run',json=self.p)
        self.assertEqual(result.status_code,200)
        self.assertNotIn('x-prediction-handle',result.headers)
        self.assertFalse(active)
