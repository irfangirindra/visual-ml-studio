"""Synthetic holdout and scoring adversaries for the CSV contract."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from app import app
from mlcore import read_source, run_pipeline, clean_frame
from experiment import benchmark
from threshold import validate
from test_studio import nodes


def temporal(last, classification=False):
    rows=['day,x,y']
    for i,d in enumerate(pd.date_range('2024-01-01',periods=100)):
        rows.append(f'{d.date()},{last if i==99 else i%10},{i%(2 if classification else 10)}')
    return ('\n'.join(rows)+'\n').encode()


def config(algo,op=None):
    ns=nodes(algo,cv=3)
    ns[-3]['params']=dict(strategy='time',key='day',test_size=.2,seed=42)
    if op:
        ns.insert(2,dict(type='cleaner',params=dict(rules=[dict(column='x',op=op)])))
    return ns


class Contract(unittest.TestCase):
    def setUp(self):
        self.api=TestClient(app)

    def upload(self,data):
        res=self.api.post('/api/upload',files={'file':('test.csv',data)})
        self.assertEqual(res.status_code,200,res.text[:100])
        return res.json()['id']

    def test_temporal_guard_before_any_fit(self):
        a,b=map(read_source,[temporal('9'),temporal('9.0')])
        self.assertEqual(b.x.iloc[-1],'9.0')
        ns=config('linear')
        ns=[n for n in ns if n['type']!='scale']
        ref=run_pipeline(a,ns,'y')
        self.assertLess(ref['metrics']['MAE'],1e-12)
        with patch('sklearn.pipeline.Pipeline.fit',side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,'To text'):
                run_pipeline(b,ns,'y')
        for op in ['number','text']:
            outs=[]
            for df in (a,b):
                fit={}
                r=run_pipeline(df,config('linear',op),'y',fitted=fit)
                self.assertEqual((r['train_rows'],r['test_rows']),(80,20))
                self.assertNotIn('csv_source',fit['train'].attrs)
                self.assertEqual(r['input_types']['x'],op)
                outs.append((fit['train'],r['metrics']))
            pd.testing.assert_frame_equal(outs[0][0],outs[1][0])
            if op=='number':
                self.assertLess(outs[1][1]['MAE'],1e-12)
                self.assertEqual(outs[0][1],outs[1][1])

    def test_cv_and_threshold_agree(self):
        for mode in ['time','group']:
            data=[read_source(temporal(v,True)) for v in ['9','9.0']]
            args=dict(nodes=config('logistic'),target='y',folds=3,search=False,
                      algorithms=['logistic','tree_classifier'],task='classification')
            args['nodes'][-3]['params']['strategy']=mode
            for fn in [validate,lambda df,w:benchmark(df,'test',w)]:
                with self.assertRaisesRegex(ValueError,'To number'):
                    fn(data[1],args)
            args['nodes']=config('logistic','number')
            args['nodes'][-3]['params']['strategy']=mode
            a,b=[validate(df,args) for df in data]
            self.assertEqual(a,b)
            result=benchmark(data[1],'test',args)
            self.assertEqual(result['split'],a['split'])
            self.assertEqual(run_pipeline(data[1],args['nodes'],'y')['split']['validation'],result['validation'])

    def test_token_free_cohort_and_batch(self):
        for token in ('NA','NULL'):
            def csv(dirty):
                return 'x,y\n'+''.join(f'{token if dirty and i%10==0 else i%7},{i%2}\n' for i in range(200))
            rules=[dict(column='x',op='missing_token',value=token),dict(column='x',op='number')]
            ns=nodes('logistic')
            ns.insert(2,dict(type='cleaner',params=dict(rules=rules)))
            w=dict(dataset=self.upload(csv(True)),nodes=ns,target='y')
            res=self.api.post('/api/run',json=w)
            def predict(**kw):
                with patch('sklearn.pipeline.Pipeline.fit',side_effect=AssertionError):
                    out=self.api.post('/api/predict',json=dict(handle=res.headers['X-Prediction-Handle'],workflow=w,**kw))
                self.assertEqual(out.status_code,200,out.text[:200])
                return out.json()
            for dirty in [True,False]:
                recent=predict(recent=csv(dirty))
                self.assertTrue(recent['metrics'])
                self.assertEqual(recent['features'][0]['recent_n'],180 if dirty else 200)
            self.assertFalse(predict(recent='x\n1\n2\n')['metrics'])
            batch=predict(csv=f'x\n{token}\n3\n')
            self.assertEqual(batch['rows'][1],predict(values={'x':'3'})['current'])
            self.assertTrue(batch['notes'][0])

    def test_exact_numeric_looking_token_and_text_codes(self):
        # Recent cohort appears wholly numeric. Matching must precede parsing.
        xs=[' 001','1','9.0','9']
        data='x,y\n'+''.join(f'{xs[i%4]},{i%2}\n' for i in range(200))
        ns=nodes('logistic')
        rules=[dict(column='x',op='missing_token',value='9.0'),dict(column='x',op='text')]
        ns.insert(2,dict(type='cleaner',params=dict(rules=rules)))
        w=dict(dataset=self.upload(data),nodes=ns,target='y')
        res=self.api.post('/api/run',json=w)
        body=dict(handle=res.headers['X-Prediction-Handle'],workflow=w)
        batch=self.api.post('/api/predict',json=dict(body,csv='x\n 001\n1\n9.0\n9')).json()
        self.assertTrue(batch['notes'][2])
        self.assertFalse(batch['notes'][3])
        self.assertNotEqual(batch['rows'][0]['value'],batch['rows'][1]['value'])
        recent='x,y\n'+''.join(f'{["9.0","1"][i%2]},{i%2}\n' for i in range(200))
        reviewed=self.api.post('/api/predict',json=dict(body,recent=recent)).json()
        self.assertEqual(reviewed['features'][0]['recent_n'],100)
        self.assertTrue(reviewed['metrics'])

    def test_single_column_and_padded_codes(self):
        frame=read_source(b'x\n""\n \n1\n')
        self.assertEqual(len(frame),3)
        self.assertTrue(pd.isna(frame.x[0]))
        self.assertEqual(frame.x[1],' ')
        for code in (' 001','2 ','+01','-02','00','1 0','001'):
            df=read_source(f'x\n{code}\n2\n'.encode())
            self.assertEqual(df.x[0],code)
        with self.assertRaisesRegex(ValueError,'too small'):
            read_source(b'x\n1e-400\n1e-300\n')
        with self.assertRaisesRegex(ValueError,'too small'):
            read_source(b'x\n0.000000000000000000000001\n1\n')
        nums=read_source(b'x\n9.0\n8\n')
        self.assertEqual(clean_frame(nums,[dict(column='x',op='text')]).x.tolist(),['9.0','8'])

    def test_export_and_restore(self):
        self.check_restore(config('linear','number'))

    def test_chain_export_and_restore(self):
        ns=config('linear','number')
        ns[2]['params']['rules'].extend([dict(column='x',op='text'),
            dict(column='x',op='ne',kind='text',value='1')])
        self.check_restore(ns)

    def test_dirty_export_and_restore(self):
        ns=config('linear','number')
        ns[2]['params']['rules'].insert(0,dict(column='x',op='trim'))
        self.check_restore(ns,temporal('9.0').replace(b',0,',b', 0,'))

    def check_restore(self,ns,data=None):
        data=data or temporal('9.0')
        for node in ns:
            if node['type']=='impute':node['params']['numeric']='median'
            if node['type']=='scale':node['params']['method']='standard'
        ns[-2]['params'].update(C=1,alpha=1,n_estimators=100,max_depth=0,n_neighbors=5,eps=.5,min_samples=5,n_clusters=3)
        w=dict(dataset=self.upload(data),nodes=ns,target='y')
        res=self.api.post('/api/run',json=w)
        rid=res.headers['X-Report']
        for route in ['report','markdown']:
            doc=self.api.post('/api/'+route+'/'+rid,json=w)
            self.assertEqual(doc.status_code,200)
            self.assertIn('(text)' if any(r['op']=='text' for r in ns[2]['params']['rules']) else '(number)',doc.text)
        project=self.api.post('/api/project/save',json=dict(w,lab=None,history=[]))
        self.assertEqual(project.status_code,200,project.text[:180])
        for raw,expected in [(data,200),(temporal('9'),400)]:
            reply=self.api.post('/api/project/open/'+self.upload(raw),json=project.json())
            self.assertEqual(reply.status_code,expected)
            if expected==200:
                self.assertEqual(reply.json()['nodes'],ns)
                again=self.api.post('/api/run',json=dict(w,nodes=reply.json()['nodes']))
                self.assertEqual(again.json(),res.json())
        nb=self.api.post('/api/notebook',json=w).json()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'dataset.csv'
            path.write_bytes(data)
            scope={}
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    code=''.join(cell['source']).replace("'dataset.csv'",repr(str(path)))
                    exec(code,scope)
            self.assertEqual(scope['results'],res.json())
            path.write_bytes(temporal('9'))
            with self.assertRaisesRegex(ValueError,'unchanged'):
                exec(code,scope)
