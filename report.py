"""Static, aggregate-only report. Never embed the complete plots or workflow payload."""
from datetime import datetime, timezone
from html import escape
import hashlib
import json
from projects import identity, VERSION, PARAMS
from mlcore import model_for


def binding(w):
    return hashlib.sha256(json.dumps(w,sort_keys=True).encode()).hexdigest()


def e(v):
    return escape(str(v))


def table(head,rows):
    def row(values,tag):
        return '<tr>'+''.join(f'<{tag}>{e(x)}</{tag}>' for x in values)+'</tr>'
    return '<div><table><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(r,'td') for r in rows)+'</tbody></table></div>'


def render(df,w,r):
    stamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
    cfg={n['type']:n['params'] for n in w['nodes']}
    m=r['metrics']
    p=r['plots']
    split=r.get('split')
    scope='Holdout' if split else 'In sample'
    body=['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>Business report · Visual ML Studio</title>
<style>
body{font:15px/1.45 system-ui;color:#1d1d1f;margin:auto;padding:4%;max-width:900px;overflow-wrap:anywhere}
header{border-bottom:1px solid #ccc;padding-bottom:16px;color:#0066cc;font-weight:600}
h1{font-size:32px;letter-spacing:-1px;margin:24px 0 4px}h2{font-size:19px;margin:26px 0 8px;break-after:avoid}
p{color:#505057;margin:6px 0 12px}div{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #ddd}th{background:#f5f5f7}tr{break-inside:avoid}
:first-child:is(td,th){text-align:left}small{color:#555}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px}
article{background:#f5f5f7;padding:12px;border-radius:10px;break-inside:avoid}b{display:block;font-size:21px}
:root{--font-text:system-ui, -apple-system, "SF Pro Text", BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif;--font-display:system-ui, -apple-system, "SF Pro Display", BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif}
body,button,input,select,option,textarea,svg text,code,pre{font-family:var(--font-text)}
h1,h2,h3,h4,.brand{font-family:var(--font-display);font-weight:600}
b,strong,th,.node strong,.lib-name{font-weight:600}
@media screen and (max-width:540px){th,td{padding:6px 5px;font-size:13px;overflow-wrap:normal;white-space:nowrap}td:first-child{white-space:normal;max-width:160px;overflow-wrap:break-word}h1{font-size:25px}}
@media print{body{font-size:10pt;padding:0}div{overflow:visible}table{table-layout:fixed}th,td{padding:4px}article{border:1px solid #ddd}}
</style><body>''',f'<header>Visual ML Studio {VERSION} · Business report</header>',
          f'<h1>{e(r["model"])}</h1><p>{e(r["task"].title())} · {stamp}</p>',
          f'<p>Source · {len(df):,} rows × {len(df.columns)} columns · {int(df.isna().sum().sum()):,} missing cells · {r["rows"]:,} rows used</p>']
    if split:
        body.append(f'<p>Target <strong>{e(w["target"])}</strong> · {e(split["strategy"])} split · {r["train_rows"]} training / {r["test_rows"]} holdout</p>')
    d=r.get('decision')
    if 'positive_class' in r:
        body.append('<h2>Positive class · '+e(r['positive_class'])+'</h2>')
        if d:
            body.append(f'<p>Holdout · Score ≥ {d["threshold"]} · {d["alerts"]} alerts · Weighted cost {d["cost"]:.5g}</p><section>'+
                        ''.join(f'<article>{k.title()}<b>{d[k]:.2%}</b></article>' if d[k] is not None else f'<article>{k.title()}<b>Undefined</b></article>' for k in ('precision','recall','f1'))+'</section>')
        else:
            body.append('<p>Estimator default decision rule · No custom cutoff applied.</p>')
    if 'confusion' in p:
        labels=p['confusion']['labels']
        matrix=p['confusion']['values']
        rows=[]
        def ratio(a,b): return f'{a/b:.2%}' if b else 'Undefined'
        for i,label in enumerate(labels):
            tp=matrix[i][i]
            n=sum(matrix[i])
            alerts=sum(row[i] for row in matrix)
            rows.append([label,ratio(tp,alerts),ratio(tp,n),ratio(2*tp,n+alerts),n])
        body+=['<h2>Holdout by class</h2>',table(['Class','Precision','Recall','F1','Support'],rows),
               '<h2>Confusion matrix</h2><p>Rows are actual classes. Columns are predictions.</p>']
        for start in range(0,len(labels),6):
            body.append(table(['Actual',*labels[start:start+6]],[[k,*v[start:start+6]] for k,v in zip(labels,matrix)]))
    body+=['<h2>'+scope+' metrics</h2>',table(['Metric','Value'],[(k,f'{v:.6g}') for k,v in m.items() if not k.startswith('CV ')])]
    if split:
        cv=[(k,f'{v:.6g}') for k,v in m.items() if k.startswith('CV ')]
        body+=['<h2>Training cross-validation</h2>',table(['Metric','Value'],cv) if cv else '<p>No CV scores for this run.</p>']
        imp=p.get('importance')
        body+=['<h2>Holdout permutation importance</h2>','<p>Mean change over three shuffles. Negative values indicate improvement after shuffling. Predictive association only. Do not infer causation or select features on holdout.</p>',
               table(['Feature','Accuracy loss' if r['task']=='classification' else 'MAE increase'],[(x['label'],f"{x['value']:+.6g}") for x in imp]) if imp else '<p>Unavailable.</p>']
    else:
        body.append(table(['Cluster','Count'],[(a['label'],a['count']) for a in p['clusters']]))
    body+=['<h2>Model input types</h2>','<p>'+', '.join(e(c)+' ('+e(t)+')' for c,t in r['input_types'].items())+'</p>']
    body+=['<h2>Interpretation</h2>']+['<p>'+e(a)+'</p>' for a in r['warnings']]
    if r.get('balance',{}).get('method')=='balanced':
        body.append('<p>Class weighting may shift scores. Calibration is not established.</p>')
    settings=[]
    for name,params in cfg.items():
        x={k:params[k] for k in PARAMS.get(name,[]) if k in params}
        if name=='cleaner':
            x={'rules':[{k:a[k] for k in ('column','op','format','kind') if k in a} for a in x['rules']]}
        if name=='model':
            x=model_for(params['algorithm'],params,cfg.get('split',{}).get('seed',42),cfg.get('balance')).get_params()
            if split and split['strategy']!='random' and 'probability' in x:x['probability']=False
        if name=='evaluate' and d:
            x.update({k:d[k] for k in ['positive','threshold','fp_cost','fn_cost']})
        settings.append([name.replace('_',' ').title(), ' · '.join(f'{k}={v}' for k,v in x.items()) or 'Default'])
    body+=['<h2>Workflow settings</h2>',table(['Step','Configuration'],settings),
           '<p>Filter literals omitted. Keep the project file for exact replay.</p>',
           '<small>Parsed dataset SHA-256 · '+identity(df)['fingerprint']+'</small></body></html>']
    return ''.join(body)
