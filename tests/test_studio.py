import unittest, json, io, tempfile, os
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from sklearn.datasets import load_iris,load_diabetes,load_breast_cancer
from mlcore import profile,run_pipeline,MODELS
from app import app
def nodes(model, extra=None, cv=0):
    return [{'type':s,'params':{}} for s in ['dataset','eda','impute','encode','scale','split']]+[{'type':'model','params':{'algorithm':model,**(extra or {})}},{'type':'evaluate','params':{'cv_folds':cv}}]
class StudioTests(unittest.TestCase):
    def test_profile(self):
        df=pd.DataFrame({'a':[1,2,np.nan,2], 'cat':['A','B','A','B']})
        p=profile(df);self.assertEqual(p['missing'],1);self.assertEqual(p['duplicates'],1);self.assertEqual(len(p['fields']),2)
        self.assertEqual(p['fields'][0]['unique'],2)
    def test_all_models(self):
        iris=load_iris(as_frame=True).frame;dia=load_diabetes(as_frame=True).frame
        for model,(task,_) in MODELS.items():
            with self.subTest(model=model):
                df=dia if task=='regression' else iris
                r=run_pipeline(df,nodes(model,{'n_estimators':10}),target='target')
                self.assertEqual(r['task'],task);self.assertTrue(r['metrics']);self.assertNotIn('target',r['features'])
    def test_real_csv_and_notebook(self):
        with TestClient(app) as c:
            # Deterministic mixed numeric/categorical data with missing input.
            df=pd.DataFrame({'age':list(range(60)), 'group':['a','b','c']*20, 'outcome':[0,1]*30})
            df.loc[[2,5,6],'age']=np.nan;df.loc[7,'group']=None
            r=c.post('/api/upload',files={'file':('data.csv',df.to_csv(index=False),'text/csv')});self.assertEqual(r.status_code,200)
            d=r.json();self.assertEqual(d['profile']['missing'],4)
            payload={'dataset':d['id'],'target':'outcome','nodes':nodes('logistic',cv=3)}
            r=c.post('/api/run',json=payload);self.assertEqual(r.status_code,200,r.text)
            self.assertIn('ROC AUC',r.json()['metrics']);self.assertIn('CV accuracy',r.json()['metrics'])
            original=r.json()['metrics']
            nb=c.post('/api/notebook',json=payload);self.assertEqual(nb.status_code,200)
            data=nb.json();self.assertEqual(data['nbformat'],4)
            with tempfile.TemporaryDirectory() as td:
                df.to_csv(os.path.join(td,'dataset.csv'),index=False)
                cwd=os.getcwd();os.chdir(td)
                try:
                    scope={}
                    for cell in data['cells']:
                        if cell['cell_type']=='code':exec(''.join(cell['source']),scope)
                    self.assertEqual(scope['results']['metrics'],original)
                finally:os.chdir(cwd)
    def test_validation(self):
        df=load_iris(as_frame=True).frame
        with self.assertRaises(ValueError):run_pipeline(df,nodes('linear'),'missing')
        with self.assertRaises(ValueError):run_pipeline(df,nodes('logistic')[1:],'target')
        df.loc[0,df.columns[0]]=np.nan
        ns=[n for n in nodes('logistic') if n['type']!='impute']
        with self.assertRaises(ValueError):run_pipeline(df,ns,'target')
    def test_api_and_frontend_assets(self):
        with TestClient(app) as c:
            for route in ['/','/static/app.js','/static/style.css','/api/models']:
                self.assertEqual(c.get(route).status_code,200)
            self.assertEqual(len(c.get('/api/models').json()),17)
            self.assertEqual(c.post('/api/run',json={'dataset':'missing'}).status_code,404)
            self.assertEqual(c.post('/api/upload',files={'file':('empty.csv',b'','text/csv')}).status_code,400)
if __name__=='__main__':unittest.main()
