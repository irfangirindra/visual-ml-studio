from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import app
from test_studio import nodes


class MarkdownTests(TestCase):
    def test_privacy_and_binding(self):
        c=TestClient(app)
        for kind in ['logistic','ridge','kmeans']:
            csv='user|secret,private_x,private_target\n'+''.join(f'token-{i},{i%7},{i%2}\n' for i in range(160))
            key=c.post('/api/upload',files={'file':('private.csv',csv)}).json()['id']
            ns=nodes(kind,cv=3)
            ns.insert(2,dict(type='select_features',params=dict(columns=['private_x'])))
            w=dict(dataset=key,target='private_target',nodes=ns)
            run=c.post('/api/run',json=w)
            url='/api/markdown/'+run.headers['X-Report']
            with patch('app.run_pipeline',side_effect=AssertionError):
                r=c.post(url,json=w)
                self.assertEqual(r.status_code,200)
                self.assertIn('text/markdown',r.headers['content-type'])
                self.assertIn({'logistic':'Confusion matrix','ridge':'RMSE','kmeans':'In-sample'}[kind],r.text)
                for secret in ['private','token-','user|secret',key,run.headers['X-Report']]:
                    self.assertNotIn(secret,r.text)
                ns[-1]['params']['cv_folds']=0
                self.assertEqual(c.post(url,json=w).status_code,409)

    def test_stability_and_expiry(self):
        c=TestClient(app)
        key=c.post('/api/sample/iris').json()['id']
        w=dict(dataset=key,target='target',nodes=nodes('logistic'))
        run=c.post('/api/run',json=w)
        url='/api/markdown/'+run.headers['X-Report']
        self.assertIn('No recent comparison',c.post(url,json=w).text)
        csv=c.get('/api/dataset/'+key+'/csv').text
        c.post('/api/predict',json=dict(workflow=w,handle=run.headers['X-Prediction-Handle'],recent=csv))
        md=c.post(url,json=w).text
        self.assertIn('150 of 150',md)
        self.assertNotIn('setosa',md)
        c.post('/api/run',json=w)
        self.assertEqual(c.post(url,json=w).status_code,409)
