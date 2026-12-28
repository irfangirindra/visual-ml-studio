import unittest
import pandas as pd
from fastapi.testclient import TestClient
from app import app
from mlcore import read_source, clean_frame
from test_schema_contract import config
from test_scalar import rules


class Measurements(unittest.TestCase):
    def test_contract(self):
        c=TestClient(app)
        for value,hint in [(' 0','Trim spaces'),('00','To text'),('N/A','missing token'),('0',None)]:
            with self.subTest(value=value):
                data='day,x,y\n'+''.join(f'{day.date()},{i%10 or value},{i%2}\n'
                    for i,day in enumerate(pd.date_range('2024-01-01',periods=200)))
                key=c.post('/api/upload',files={'file':('data.csv',data.encode())}).json()['id']
                ns=config('logistic','number')
                w=dict(dataset=key,nodes=ns,target='y')
                chain=ns[2]['params']['rules']=rules('number text ne')
                def preview():
                    return c.post('/api/clean-preview',json=dict(w,rules=chain))
                if hint:
                    for resp in (preview(),c.post('/api/run',json=w)):
                        self.assertEqual(resp.status_code,400)
                        self.assertIn('x: 20 incompatible',resp.json()['detail'])
                        self.assertIn(hint,resp.json()['detail'])
                if value==' 0': chain[:0]=rules('trim')
                if value=='00': chain[:]=rules('text ne')
                if value=='N/A': chain.insert(0,dict(column='x',op='missing_token',value=value))
                p=preview().json()
                self.assertEqual(sum(x['invalid'] for x in p['steps']),0)
                self.assertEqual(sum(x['masked'] for x in p['steps']),20 if value=='N/A' else 0)
                self.assertEqual(p['after'],160 if value=='N/A' else 180)
                X=clean_frame(read_source(data.encode()),chain,'y')
                if value!='N/A':self.assertEqual(X.at[0,'x'],'00' if value=='00' else '0')
                run=c.post('/api/run',json=w)
                def score(**kw):
                    body=dict(handle=run.headers['X-Prediction-Handle'],workflow=w,**kw)
                    return c.post('/api/predict',json=body)
                recent=score(recent=data).json()
                self.assertEqual(recent['recent'],len(X))
                self.assertEqual(recent['features'][0]['unseen'],0)
                self.assertEqual(recent['metrics'][0][1:],[1.,1.])
                row=score(initial=True).json()
                token='2' if value=='N/A' else value
                self.assertEqual(row['current'],score(csv='x\n'+token+'\n').json()['rows'][0])
                excluded='N/A' if value=='N/A' else '1'
                for r in [score(values={'x':excluded}),score(csv='x\n'+excluded+'\n')]:
                    self.assertEqual(r.status_code,400)
                    self.assertIn('excluded',r.text)

    def test_filter_first(self):
        raw=read_source(b'x,y\nN/A,1\n3,0\n')
        chain=[dict(column='x',op='ne',kind='text',value='N/A')]+rules('number')
        for scoring in (False,True):
            self.assertEqual(clean_frame(raw,chain,scoring=scoring).x.tolist(),[3.])
            with self.assertRaisesRegex(ValueError,'incompatible'):
                clean_frame(raw,chain[::-1],scoring=scoring)
