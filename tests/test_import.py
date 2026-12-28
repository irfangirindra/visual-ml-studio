import unittest
from fastapi.testclient import TestClient
from app import app,train_lock
from mlcore import read_source
from test_studio import nodes


class ImportTests(unittest.TestCase):
    def test_delimiters(self):
        self.assertEqual(read_source(b'visits\n12\n13\n').shape,(2,1))
        for sep in [',',';','|','\t']:
            df=read_source(f'\ufeffcity{sep}count\n"Bali, ID"{sep}42\n"two\nlines"{sep}\n'.encode())
            self.assertEqual(df.shape,(2,2))
            self.assertEqual(df.iloc[0,0],'Bali, ID')
            self.assertEqual(df.isna().sum().sum(),1)

    def test_invalid(self):
        c=TestClient(app)
        for raw in ['', 'a,b\n1,2,3\n','a,b\n1\n','a,a\n1,2','a,\n1,2','a,b\n"unclosed,2']:
            self.assertEqual(c.post('/api/upload',files={'file':('d.csv',raw)}).status_code,400)

    def test_busy_and_handles(self):
        c=TestClient(app)
        w=dict(dataset=c.post('/api/sample/iris').json()['id'],nodes=nodes('logistic'),target='target')
        run=c.post('/api/run',json=w)
        with train_lock:
            for api in ['run','threshold','compare']:
                self.assertEqual(c.post('/api/'+api,json=w).status_code,409)
        self.assertEqual(c.post('/api/run',json=w).status_code,200)
        self.assertEqual(c.post('/api/report/'+run.headers['X-Report'],json=w).status_code,409)
        self.assertEqual(c.post('/api/predict',json=dict(handle=run.headers['X-Prediction-Handle'],workflow=w)).status_code,409)

    def test_coded_population(self):
        raw=('x,label\n'+''.join(f'{i},{["NA","West","East"][i%3]}\n' for i in range(150))).encode()
        c=TestClient(app)
        d=c.post('/api/upload',files={'file':('codes.csv',raw)}).json()
        self.assertEqual(d['profile']['missing'],0)
        self.assertEqual(c.get('/api/dataset/'+d['id']+'/csv').content,raw)
        w=dict(dataset=d['id'],nodes=nodes('logistic',cv=3),target='label')
        res=c.post('/api/run',json=w)
        r=res.json()
        self.assertEqual((r['rows'],r['train_rows'],r['test_rows']),(150,120,30))
        self.assertEqual(r['plots']['confusion']['labels'],['East','NA','West'])
        self.assertIn('development CV',c.post('/api/report/'+res.headers['X-Report'],json=w).text)
        self.assertIn('development CV',c.post('/api/markdown/'+res.headers['X-Report'],json=w).text)

    def test_codes_blanks_and_tokens(self):
        from mlcore import clean_frame
        for sep in ',;|\t':
            d=read_source(('id,amount,group\n001,-2.5,NA\n1,1e3,NULL\n09,0,\n'.replace(',',sep)).encode())
            self.assertEqual(d.id.tolist(),['001','1','09'])
            self.assertEqual(d.amount.tolist(),[-2.5,1000,0])
            self.assertEqual(d.group.isna().sum(),1)
            rule=dict(column='group',op='missing_token',value='NA')
            self.assertEqual(clean_frame(d,[rule]).group.isna().sum(),2)
            self.assertEqual(d.group[1],'NULL')
            with self.assertRaises(ValueError):clean_frame(d,[rule],'group')

    def test_target_accounting(self):
        from mlcore import run_pipeline
        raw=('x,y\n'+''.join(f'{i},{i%2}\n' for i in range(80))+'80,\n').encode()
        r=run_pipeline(read_source(raw),nodes('logistic'),'y')
        self.assertIn('1 missing targets',' '.join(r['warnings']))
        self.assertEqual(r['rows'],80)
