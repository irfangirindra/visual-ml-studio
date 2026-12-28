import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from test_studio import nodes
from app import app


class Reports(unittest.TestCase):
    def test_tasks(self):
        c=TestClient(app)
        for algo in ['logistic','ridge','kmeans']:
            csv='<img src=x>,private,y\n'+''.join(f'{i%7},secret-{i},{i%2}\n' for i in range(90))
            key=c.post('/api/upload',files={'file':('private.csv',csv,'text/csv')}).json()['id']
            ns=nodes(algo,cv=3)
            ns.insert(2,dict(type='select_features',params=dict(columns=['<img src=x>'])))
            ns.insert(2,dict(type='cleaner',params=dict(rules=[dict(column='private',op='ne',kind='text',value='secret-42')])))
            w=dict(dataset=key,nodes=ns,target='y')
            run=c.post('/api/run',json=w)
            self.assertEqual(run.status_code,200,run.text[:150])
            url='/api/report/'+run.headers['X-Report']
            with patch('app.run_pipeline',side_effect=AssertionError):
                out=c.post(url,json=w)
                self.assertEqual(out.status_code,200)
                self.assertIn('&lt;img src=x&gt;',out.text)
                for x in ('secret-',key,'<img','<script','private.csv'):
                    self.assertNotIn(x,out.text)
                self.assertIn(dict(logistic='Confusion matrix',ridge='RMSE',kmeans='In sample')[algo],out.text)
                if algo!='kmeans':self.assertIn('CV std',out.text)
                w['nodes'][-1]['params']['cv_folds']=5
                self.assertEqual(c.post(url,json=w).status_code,409)
