from pathlib import Path
from uuid import uuid4
from collections import OrderedDict
import io,json,threading
import pandas as pd
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sklearn.datasets import load_iris, load_diabetes, load_wine
from mlcore import read_source,profile,run_pipeline,MODELS,LABELS
from threshold import guard,validate

ROOT=Path(__file__).resolve().parent
app=FastAPI(title='Visual ML Studio',version='0.15.0',docs_url=None,redoc_url=None)
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
datasets=OrderedDict()
source_csv={}
train_lock=threading.Lock()
import prediction
active={}


def add(df,name,target=None,example=None,raw=None):
    if df.empty or not len(df.columns): raise ValueError('CSV has no data.')
    if len(df)>100000 or len(df.columns)>200: raise ValueError('Limit: 100,000 rows and 200 columns.')
    key=uuid4().hex; p=profile(df); p['example']=example; datasets[key]=(df,name,p)
    p['protected']=df.attrs.get('protected',[])
    if raw is not None: source_csv[key]=raw
    while len(datasets)>4:
        expired,_=datasets.popitem(last=False)
        source_csv.pop(expired,None)
    return {'id':key,'name':name,'profile':p,'target':target}

def get(key):
    if key not in datasets: raise HTTPException(404,'Dataset expired or not loaded. Upload it again.')
    return datasets[key]

@app.get('/')
def home(): return FileResponse(ROOT/'static'/'index.html')

@app.get('/api/models')
def models(): return {k:{'label':LABELS[k],'task':v[0]} for k,v in MODELS.items()}

@app.post('/api/sample/{kind}')
def sample(kind:str):
    options={'iris':load_iris,'wine':load_wine,'diabetes':load_diabetes}
    if kind not in options: raise HTTPException(404,'Unknown sample.')
    d=options[kind](as_frame=True); df=d.frame.copy()
    if kind!='diabetes': df['target']=df['target'].map(lambda x:str(d.target_names[int(x)]))
    return add(df,kind+'.csv','target',kind)

@app.post('/api/upload')
async def upload(file:UploadFile=File(...)):
    raw=await file.read(25*1024*1024+1)
    if len(raw)>25*1024*1024: raise HTTPException(413,'CSV must be below 25 MB.')
    try:
        df=read_source(raw)
        return add(df,Path(file.filename or 'dataset.csv').name,raw=raw)
    except Exception as e: raise HTTPException(400,str(e)[:400])

@app.get('/api/dataset/{key}/csv')
def download(key:str):
    df,name,_=get(key)
    return Response(source_csv[key] if key in source_csv else df.to_csv(index=False),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="dataset.csv"'})

@app.post('/api/run')
def run(payload:dict,response:Response):
    df,_,_=get(payload.get('dataset'))
    if not train_lock.acquire(False): raise HTTPException(409,'Another training task is running.')
    try:
        guard(payload)
        fit={}
        result=run_pipeline(df,payload.get('nodes'),payload.get('target'),fitted=fit)
        reference=fit.get("train")
        state=prediction.session(df,payload,fit) if fit else None
        active.clear()
        reports.clear()
        try:
            rid=uuid4().hex
            reports[rid]=(report.binding(payload),report.render(df,payload,result),result,state)
            response.headers["X-Report"]=rid
        except Exception:
            import logging
            logging.exception("Report unavailable")
        if state:
            state.update(reference=reference,baseline=result)
            token=uuid4().hex
            active[token]=state
            response.headers['X-Prediction-Handle']=token
        return result
    except Exception as e: raise HTTPException(400,str(e)[:400])
    finally: train_lock.release()

@app.post('/api/notebook')
def notebook(payload:dict):
    data,name,_=get(payload.get('dataset'))
    verify=''
    if 'csv_source' in data.attrs:
        import hashlib
        digest=hashlib.sha256(data.attrs['csv_source']).hexdigest()
        verify=("import hashlib\nif hashlib.sha256(raw).hexdigest() != "+repr(digest)+
                ":\n    raise ValueError('Use the original, unchanged CSV for this workflow.')\n")
    nodes=payload.get('nodes'); target=payload.get('target')
    from mlcore import parse_pipeline
    try: guard(payload)
    except ValueError as e: raise HTTPException(400,str(e))
    source=(ROOT/'mlcore.py').read_text()
    def cell(code): return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'id':uuid4().hex[:8],'source':code.splitlines(keepends=True)}
    cells=[{'cell_type':'markdown','id':uuid4().hex[:8],'metadata':{},'source':['# Visual ML Studio workflow\n','Install pandas, numpy and scikit-learn. Place the CSV beside this notebook. For a built-in sample, use the exported dataset CSV. All supervised preprocessing fits only on training data.']},
        cell(source),cell('CSV_PATH = '+repr('dataset.csv')+'\nTARGET = '+repr(target)+'\nNODES = '+repr(nodes)+'\nfrom pathlib import Path\nraw = Path(CSV_PATH).read_bytes()\n'+verify+'df = read_source(raw)\neda = profile(df)\nprint({k:eda[k] for k in ("rows","columns","missing","duplicates")})\nresults = run_pipeline(df, NODES, TARGET)\nresults["metrics"]')]
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
    return Response(json.dumps(nb,indent=2),media_type='application/x-ipynb+json',headers={'Content-Disposition':'attachment; filename="visual-ml-workflow.ipynb"'})

@app.post('/api/compare')
def compare(payload:dict):
    from experiment import benchmark
    df,name,_=get(payload.get('dataset'))
    if not train_lock.acquire(False):
        raise HTTPException(409,'Another training task is running.')
    try:
        return benchmark(df, name, payload)
    except Exception as e:
        raise HTTPException(400,str(e)[:400])
    finally:
        train_lock.release()

@app.post('/api/review')
def review(payload:dict):
    from review import inspect_features
    df,_,_=get(payload.get('dataset'))
    try:
        return inspect_features(df,payload['nodes'],payload.get('target'))
    except Exception as e:
        raise HTTPException(400,str(e)[:400])

@app.post('/api/clean-preview')
def clean_preview(payload:dict):
    from mlcore import clean_frame
    df,_,_=get(payload.get('dataset'))
    try:
        return clean_frame(df,payload.get('rules'),payload.get('target'),preview=True)
    except (ValueError,TypeError,OverflowError) as e:
        raise HTTPException(400,str(e)[:400])

@app.post('/api/threshold')
def threshold(payload:dict):
    df,_,_=get(payload.get('dataset'))
    if not train_lock.acquire(False):
        raise HTTPException(409,'Another training task is running.')
    try:
        return validate(df,payload)
    except Exception as e:
        raise HTTPException(400,str(e)[:400])
    finally:
        train_lock.release()

@app.post('/api/predict')
async def predict_request(request:Request):
    # Bound the JSON envelope before decoding it. CSV limits apply to decoded text.
    data=bytearray()
    async for part in request.stream():
        if len(data)+len(part)>10*1024**2:
            raise HTTPException(413,'Prediction request exceeds 10 MiB. Split the file.')
        data.extend(part)
    try:
        payload=json.loads(data)
    except (ValueError,RecursionError):
        raise HTTPException(400,'Invalid prediction request.')
    if not isinstance(payload,dict):
        raise HTTPException(400,'Expected a prediction request object.')
    return await run_in_threadpool(predict,payload)


def predict(payload:dict):
    if not train_lock.acquire(False):
        raise HTTPException(409,'A training or scoring job is running. Try again.')
    try:
        state=active.get(payload.get('handle'))
        if not state or state['workflow']!=payload.get('workflow'):
            raise HTTPException(409,'Prediction expired or workflow changed. Run the pipeline again.')
        df,_,_=get(state['workflow']['dataset'])
        if 'recent' in payload:
            from stability import compare, ReviewError
            state.pop('recent_review',None)
            try:
                state['recent_review']=compare(state,payload['recent'])
                return state['recent_review']
            except Exception as exc:
                if isinstance(exc,ReviewError):raise
                raise HTTPException(400,'Check the recent CSV against the fitted feature schema.')
        if 'csv' in payload:
            return prediction.batch(df,state,payload['csv'],payload.get('keep_exclusions',False))
        return prediction.predict(df,state,payload)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400,str(e)[:400])
    finally:
        train_lock.release()

@app.post('/api/split-preview')
def split_preview(payload:dict):
    from mlcore import parse_pipeline, clean_frame, supervised_split, validation_folds, split_settings
    df,_,_=get(payload.get('dataset'))
    try:
        cfg=parse_pipeline(payload['nodes'])
        task=MODELS.get(cfg['model'].get('algorithm'),(None,))[0]
        target=payload.get('target')
        if task not in ('classification','regression') or target not in df:
            raise ValueError('Choose a supervised model and target first.')
        mode,key=split_settings(cfg,target)
        if key and key not in df: raise ValueError('Select a source column for the split.')
        df=clean_frame(df,cfg.get('cleaner',{}).get('rules',[]),target)
        if 'drop_duplicates' in cfg: df=df.drop_duplicates()
        df=df[df[target].notna()]
        params=cfg['split']
        seed=max(0,min(int(params.get('seed',42)),2**32-1))
        size=float(params.get('test_size',.2))
        if not .1<=size<=.5 or len(df)<12: raise ValueError('Use at least 12 rows and a 10–50% holdout.')
        _,_,y,_,plan=supervised_split(df,df[[]],target,task,cfg,seed,size)
        info=plan['summary']
        try:
            _,info['validation']=validation_folds(plan,y,int(payload.get('folds',3)))
        except ValueError as e:
            info['warning']=str(e)
        return info
    except (ValueError,KeyError,TypeError) as e:
        raise HTTPException(400,str(e)[:400])

import projects

async def project_body(request):
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>projects.LIMIT:
            raise HTTPException(413,'Project exceeds 512 KiB.')
        data.extend(chunk)
    try:
        return projects.read(data)
    except ValueError as exc:
        raise HTTPException(400,str(exc))


@app.post('/api/project/save')
async def save_project(request:Request):
    data=await project_body(request)
    try:
        df,_,_=get(data['dataset'])
        return Response(projects.save(df,data),media_type='application/json')
    except (ValueError,KeyError,TypeError,AttributeError,OverflowError,IndexError) as e:
        raise HTTPException(400,str(e)[:240])


@app.post('/api/project/open/{key}')
async def open_project(key:str,request:Request):
    data=await project_body(request)
    df,_,_=get(key)
    try:
        return projects.restore(df,key,data)
    except (ValueError,KeyError,TypeError,AttributeError,OverflowError,IndexError) as e:
        raise HTTPException(400,str(e)[:240])


@app.post('/api/balance')
def balance_preview(payload:dict):
    from mlcore import parse_pipeline, balance_summary
    df,_,_=get(payload.get('dataset'))
    try:
        nodes=payload['nodes']
        method=parse_pipeline(nodes)['balance']['method']
        _,y,_,_,_,_=run_pipeline(df,nodes,payload.get('target'),training_partition=True)
        return balance_summary(y,method)
    except (ValueError,KeyError,TypeError) as exc:
        raise HTTPException(400,str(exc)[:240])

import report
reports={}

@app.post('/api/report/{rid}')
def business_report(rid:str,payload:dict):
    saved=reports.get(rid)
    if not saved or saved[0]!=report.binding(payload):
        raise HTTPException(409,'Report expired or settings changed. Run again.')
    return Response(saved[1],media_type='text/html',headers={'Cache-Control':'no-store'})


@app.post('/api/markdown/{rid}')
def markdown_review(rid:str,payload:dict):
    from ai_review import render
    if not train_lock.acquire(False):
        raise HTTPException(409,'Wait for training or scoring to finish.')
    try:
        saved=reports.get(rid)
        if not saved or saved[0]!=report.binding(payload):
            raise HTTPException(409,'Run expired or settings changed. Run again before exporting.')
        df,_,profile_data=get(payload['dataset'])
        recent=(saved[3] or {}).get('recent_review')
        return Response(render(df,profile_data,payload,saved[2],recent),media_type='text/markdown',
                        headers={'Cache-Control':'no-store','Content-Disposition':'attachment; filename="AI-review.md"'})
    finally:
        train_lock.release()
