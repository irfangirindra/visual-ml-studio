import unittest
import pandas as pd
from fastapi.testclient import TestClient
from app import app
from mlcore import clean_frame, read_source, run_pipeline, validation_folds
from test_schema_contract import temporal, config


def rules(order):
    return [dict(column='x',op=op,**(dict(kind='text',value='1') if op=='ne' else {}))
            for op in order.split()]


class Scalar(unittest.TestCase):
    def test_pairs(self):
        for order in ('number text ne','number ne text','trim number lower upper ne text','number text'):
            expected=None
            for last in ('9','9.0','9e0','+9.00'):
                with self.subTest(order=order,last=last):
                    src=read_source(temporal(last,True))
                    ns=config('logistic','number')
                    chain=ns[2]['params']['rules']=rules(order)
                    frame=clean_frame(src,chain,'y')
                    ids=[i for i in range(100) if 'ne' not in order.split() or i%10!=1]
                    self.assertEqual(list(frame.index),ids)
                    self.assertEqual(frame.x.tolist(),[str(i%10) for i in ids])
                    X,y,_,_,n,plan=run_pipeline(src,ns,'y',training_partition=True)
                    folds,_=validation_folds(plan,y,3)
                    fit={}
                    metrics=run_pipeline(src,ns,'y',fitted=fit)['metrics']
                    model=fit['model']
                    snapshot=(X.index.tolist(),n,[(X.index[a].tolist(),X.index[b].tolist()) for a,b in folds],
                              model[:-1].transform(X).tolist(),
                              model[:-1].get_feature_names_out().tolist(),metrics,
                              model.predict_proba(frame[['x']]).tolist())
                    if expected is None:expected=snapshot
                    self.assertEqual(snapshot,expected)

    def test_tokens(self):
        raw=b'x,y\n1,0\n1.0,0\n-0,0\n3.50,0\n2e1,0\nNULL,0\n,0\n'
        src=read_source(raw)
        self.assertEqual(clean_frame(src,rules('text'),'y').x.tolist()[:2],['1','1.0'])
        chain=[dict(column='x',op='missing_token',value='NULL')]+rules('number text')
        for score in (False,True):
            x=clean_frame(src,chain,'y',scoring=score).x
            self.assertEqual(list(x[:5]),['1','1','0','3.5','20'])
            self.assertTrue(x.iloc[5:].isna().all())
            with self.assertRaisesRegex(ValueError,'too small'):
                clean_frame(pd.DataFrame({'x':['1e-400']}),chain,scoring=score)

    def test_replay(self):
        c=TestClient(app)
        for last in ('9','9.0'):
            data='\n'.join(temporal('9',True).decode().splitlines()[:-1])+'\n'
            data+=''.join(f'{d.date()},{last if i==199 else i%10},{i%2}\n'
                          for i,d in enumerate(pd.date_range('2024-04-09',periods=101),99))
            key=c.post('/api/upload',files={'file':('data.csv',data.encode())}).json()['id']
            ns=config('logistic','number')
            ns[2]['params']['rules']=rules('number text')
            w=dict(dataset=key,nodes=ns,target='y')
            run=c.post('/api/run',json=w)
            def score(**kw):
                return c.post('/api/predict',json=dict(workflow=w,handle=run.headers['X-Prediction-Handle'],**kw)).json()
            one=score(values={'x':'1'})['current']
            batch=score(csv='x\n1.0\n1e0\n2\n')['rows']
            self.assertEqual(batch[:2],[one,one])
            self.assertGreater(max(one['probabilities']),.7)
            review=score(recent=data)
            self.assertEqual(review['features'][0]['unseen'],0)
            self.assertEqual(review['metrics'][0][1:],[1.,1.])
