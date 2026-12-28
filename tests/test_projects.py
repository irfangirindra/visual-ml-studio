import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from fastapi.testclient import TestClient
from app import app


class Projects(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        self.csv='customer,x,y\n'+''.join(f'Private-{i},{i%9},{"Stay" if i%2 else "Churn"}\n' for i in range(80))
        def n(kind,**p):
            return dict(type=kind,params=p)
        self.w=dict(dataset=self.upload(self.csv),target='y',nodes=[
            n('dataset'),n('cleaner',rules=[dict(column='customer',op='trim')]),
            n('select_features',columns=['x']),n('impute',numeric='median'),
            n('split',strategy='random',key='',seed=31,test_size=.25),
            n('model',algorithm='logistic',C=1,alpha=1,n_estimators=100,max_depth=0,n_neighbors=5,
              eps=.5,min_samples=5,n_clusters=3),n('evaluate',cv_folds=0)])

    def upload(self,csv):
        return self.c.post('/api/upload',files={'file':('customers.csv',csv,'text/csv')}).json()['id']

    def save(self):
        r=self.c.post('/api/project/save',json=dict(self.w,lab=None,history=[]))
        self.assertEqual(r.status_code,200,r.text[:180])
        for text in ['Private-','signature',self.w['dataset']]:
            self.assertNotIn(text,r.text)
        return r.json()

    def test_previous_patch_still_requires_original_bytes(self):
        doc = self.save()
        for version in ('0.13.5', '0.13.6', '0.13.7', '0.13.8', '0.13.9', '0.14.0'):
            doc['studio'] = version
            for csv, expected in [(self.csv, 200), (self.csv.replace('\n', '\r\n'), 400)]:
                response = self.c.post('/api/project/open/' + self.upload(csv), json=doc)
                self.assertEqual(response.status_code, expected)

    def test_new_session_policy_and_notebook(self):
        signature=self.c.post('/api/threshold',json=self.w).json()['signature']
        self.w['nodes'][-1]['params']['decision']=dict(signature=signature,positive='Churn',threshold=.25,fp_cost=1,fn_cost=5)
        first=self.c.post('/api/run',json=self.w)
        doc=self.save()
        key=self.upload(self.csv)
        self.assertNotEqual(key,self.w['dataset'])
        res=self.c.post('/api/project/open/'+key,json=doc)
        self.assertEqual(res.status_code,200,res.text[:180])
        wf=dict(dataset=key,target=res.json()['target'],nodes=res.json()['nodes'])
        self.assertNotEqual(signature,wf['nodes'][-1]['params']['decision']['signature'])
        self.assertEqual(self.c.post('/api/predict',json=dict(workflow=wf,handle=first.headers['X-Prediction-Handle'])).status_code,409)
        self.assertEqual(first.json(),self.c.post('/api/run',json=wf).json())
        nb=self.c.post('/api/notebook',json=wf).json()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'dataset.csv'
            path.write_text(self.csv)
            ns={}
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    exec(''.join(cell['source']).replace("'dataset.csv'",repr(str(path))),ns)
            self.assertEqual(ns['results'],first.json())
        self.w['nodes'][4]['params']['seed']=30
        self.assertEqual(self.c.post('/api/project/save',json=dict(self.w,lab=None,history=[])).status_code,400)

    def test_identity(self):
        doc=self.save()
        for s in [self.csv.replace('Private-7','New'),self.csv.replace('customer','account'),
                  '\n'.join(self.csv.splitlines()[:1]+self.csv.splitlines()[:0:-1])]:
            r=self.c.post('/api/project/open/'+self.upload(s),json=doc)
            self.assertIn('Dataset mismatch',r.text)

    def test_invalid(self):
        original=self.save()
        url='/api/project/open/'+self.w['dataset']
        for change in [dict(version=2),dict(studio='0.7.0'),dict(nodes=[]),dict(history=[{}]),dict(script='bad')]:
            self.assertEqual(self.c.post(url,json={**original,**change}).status_code,400)
        for patch in [dict(C=-1),dict(algorithm='invalid'),dict(extra='x'),dict(n_neighbors=True)]:
            doc=deepcopy(original)
            doc['nodes'][-2]['params'].update(patch)
            self.assertEqual(self.c.post(url,json=doc).status_code,400)
        for data in [b'{"version":1,"version":2}',b'\xff',b'[]',b'NaN']:
            self.assertEqual(self.c.post(url,content=data).status_code,400)
        self.assertEqual(self.c.post(url,content=b' '*524289).status_code,413)
