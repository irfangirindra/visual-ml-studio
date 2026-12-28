"""Aggregate-only Markdown. Alias uploaded names and labels before formatting."""
import re
from projects import VERSION
from review import inspect_features
from mlcore import model_for


def safe(x):
    if x is None:return '—'
    if isinstance(x,float):return f'{x:.6g}'
    return re.sub(r'([\\`*_{}\[\]()<>#+!|~&])',r'\\\1',' '.join(str(x).split()))


def render(df,profile,w,r,recent=None):
    cfg={n['type']:n['params'] for n in w['nodes']}
    ids={c:f'F{i:02}' for i,c in enumerate(df,1)}
    rules=cfg.get('cleaner',{}).get('rules',[])
    for rule in rules:
        if rule['op']=='date':
            for part in ('year','month','weekday'):
                ids[rule['column']+'_'+part]=ids[rule['column']]+'-'+part
    task=r['task']
    split=r.get('split')
    source=profile.get('example')
    out=['# Model review · Visual ML Studio '+VERSION]
    def line(s):out.append(s)
    def title(s):line('## '+s)
    def table(head,rows):
        def row(v):return '| '+' | '.join(map(safe,v))+' |'
        line('\n'.join([row(head),row(['---']*len(head))]+[row(v) for v in rows]))
    line('Business goal (optional): not supplied. Confirm the intended decision and error costs before interpreting results.')
    line('Source: '+('built-in example · '+safe(source) if source else 'uploaded CSV · real or synthetic provenance unverified')+'. Field aliases follow source column order. Class aliases follow matrix order.')
    line('Task: '+task+' · Target: '+(ids[w['target']] if split else 'not applicable')+' · Model: '+safe(r['model']))
    title('Source quality')
    line(f"{profile['rows']} rows × {profile['columns']} fields · {profile['missing']} missing cells · {profile['duplicates']} duplicate rows · {r['rows']} rows used.")
    table(['Field','Type','Missing','Distinct','IQR flags'],[[ids[x['name']],x['dtype'],x['missing'],x['unique'],x.get('outliers')] for x in profile['fields']])
    title('Workflow')
    line(' → '.join(n.replace('_',' ').title() for n in cfg))
    line('Model inputs: '+', '.join(ids[c]+' ('+r['input_types'][c]+')' for c in r['features']))
    for rule in rules:line('Cleaning: '+ids[rule['column']]+' · '+safe(rule['op'])+' (comparison literals withheld).')
    for node,k in [('impute','numeric'),('scale','method'),('balance','method')]:
        if node in cfg:line(node.title()+': '+safe(cfg[node].get(k,'default')))
    seed=int(cfg.get('split',{}).get('seed',42))
    params=model_for(cfg['model']['algorithm'],cfg['model'],seed,cfg.get('balance')).get_params()
    if split and split['strategy']!='random' and 'probability' in params:params['probability']=False
    line('Estimator settings: '+', '.join(safe(k)+'='+safe(v) for k,v in params.items() if v!='deprecated'))
    if split:
        title('Evaluation design')
        line(f"{split['strategy']} split · key {ids.get(split.get('key'),'none')} · seed {seed} · {r['train_rows']} training / {r['test_rows']} held out.")
        cv=[[k,v] for k,v in r['metrics'].items() if k.startswith('CV ')]
        line('Training CV folds requested: '+str(int(cfg.get('evaluate',{}).get('cv_folds',0)))+'. Experiment Lab rankings are separate and excluded.')
        if cv:table(['Training CV','Value'],cv)
        else:line('No training CV results available for this run.')
    title('Holdout metrics' if split else 'In-sample cluster metrics')
    table(['Metric','Value'],[[k,v] for k,v in r['metrics'].items() if not k.startswith('CV ')])
    p=r['plots']
    if 'confusion' in p:
        cm=p['confusion']
        matrix=cm['values']
        classes=[f'C{i+1}' for i in range(len(matrix))]
        if 'positive_class' in r:
            d=r.get('decision')
            line('Positive: '+classes[cm['labels'].index(r['positive_class'])]+(' · threshold ≥ '+str(d['threshold'])+f" · FP cost {d['fp_cost']} · FN cost {d['fn_cost']} · alerts {d['alerts']}" if d else ' · estimator default decision, no applied cutoff.'))
        rows=[]
        for i,row in enumerate(matrix):
            tp=row[i];n=sum(row);pred=sum(x[i] for x in matrix)
            rows.append([classes[i],tp/pred if pred else None,tp/n if n else None,2*tp/(n+pred) if n+pred else None,n])
        table(['Class','Precision','Recall','F1','Support'],rows)
        line('Confusion matrix · rows actual, columns predicted. A dash denotes unavailable or undefined.')
        table(['Actual',*classes],[[k,*v] for k,v in zip(classes,matrix)])
    if 'clusters' in p:table(['Cluster','Rows'],[[a['label'],a['count']] for a in p['clusters']])
    title('Feature checks')
    if split:
        try:
            checks=inspect_features(df,w['nodes'],w['target'])
            flags=[[ids[a['name']],a['advice'],len(a['reasons'])] for a in checks['items'] if a['reasons']]
            line('Training-only review of candidate inputs. Check reasons locally before changing features.')
            if flags:table(['Field','Suggestion','Flags'],flags)
            else:line('No review flags detected. Leakage is still possible.')
        except ValueError:line('Training feature review unavailable.')
    else:line('Supervised feature review not applicable.')
    if p.get('importance'):
        table(['Field','Holdout permutation '+('accuracy loss' if task=='classification' else 'MAE increase')],[[ids[x['label']],x['value']] for x in p['importance']])
    else:line('Permutation importance unavailable.')
    title('Latest stability check')
    if not recent:line('No recent comparison available for this run.')
    else:
        line(f"{recent['recent']} of {recent['uploaded']} recent rows used. KS or total variation compares training and recent distributions. Missing change is a fraction. Contribution uses the holdout scoring rule.")
        if recent.get('reason'):line(safe(recent['reason']))
        if recent['metrics']:table(['Metric','Holdout','Recent'],recent['metrics'])
        table(['Field','Measure','Shift','Missing change','Unseen share','Recent contribution','Action'],[[ids[v['name']],v['measure'],v.get('distance'),v.get('delta'),v.get('unseen'),v.get('current'),v['action']] for v in recent['features']])
        for msg in recent['warnings']:line(safe(msg))
    title('Review limits')
    for msg in r['warnings']:line(safe(msg))
    line('Check timestamp availability, repeated entities and target proxies. Drift alone cannot establish lost relevance. Permutation effects are predictive, not causal. Correlated inputs may mask effects. Do not tune on holdout. Small groups may be identifiable even in aggregate.')
    return '\n\n'.join(out)+'\n'
