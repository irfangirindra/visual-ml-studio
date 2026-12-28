let reportId=null;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const format=v=>v==null?'—':typeof v==='number'?Number.isInteger(v)?v.toLocaleString():Number(v.toPrecision(4)).toLocaleString(undefined,{maximumFractionDigits:5}):String(v);
const TYPES={
 dataset:{name:'Dataset',sub:'CSV or example',icon:'▤',color:'#8fb7ff',group:'DATA',params:{}},
 eda:{name:'Auto EDA',sub:'Profile & explore',icon:'◫',color:'#8fb7ff',group:'DATA',params:{}},
 cleaner:{name:'Data Cleaning',sub:'Filter, convert & format',icon:'✧',color:'#0066cc',group:'TRANSFORM',params:{rules:[]}},
 drop_duplicates:{name:'Remove duplicates',sub:'Exact duplicate rows',icon:'≋',color:'#a1d4d0',group:'TRANSFORM',params:{}},
 select_features:{name:'Select features',sub:'Choose input columns',icon:'☷',color:'#a1d4d0',group:'TRANSFORM',params:{columns:[]}},
 impute:{name:'Impute nulls',sub:'Missing values',icon:'⊞',color:'#a1d4d0',group:'TRANSFORM',params:{numeric:'median'}},
 encode:{name:'One-hot encode',sub:'Categorical features',icon:'⌗',color:'#a1d4d0',group:'TRANSFORM',params:{}},
 scale:{name:'Scale features',sub:'Normalize numeric values',icon:'↔',color:'#a1d4d0',group:'TRANSFORM',params:{method:'standard'}},
 balance:{name:'Balance classes',sub:'Training weights',icon:'⚖',color:'#0066cc',group:'VALIDATE',params:{method:'none'}},
 split:{name:'Train / test split',sub:'Holdout validation',icon:'◐',color:'#efbd77',group:'VALIDATE',params:{test_size:.2,seed:42,strategy:'random',key:''}},
 model:{name:'ML model',sub:'Classification / regression / clustering',icon:'◇',color:'#c5a4fa',group:'MODEL',params:{algorithm:'rf_classifier',n_estimators:100,max_depth:0,C:1,alpha:1,n_neighbors:5,n_clusters:3,eps:.5,min_samples:5}},
 evaluate:{name:'Evaluate',sub:'Metrics & threshold',icon:'▥',color:'#83dab0',group:'VALIDATE',params:{cv_folds:0}}
};
let dataset=null,models={},nodes=[],selected=null,target='',result=null,busy=false,drag=null;
let nodeSequence=0;
const newNodeId=()=>'node-'+(++nodeSequence);
const mk=t=>({id:newNodeId(),type:t,params:JSON.parse(JSON.stringify(TYPES[t].params))});
const cfg=()=>({dataset:dataset?.id,target:target||null,nodes:nodes.map(({type,params})=>({type,params}))});
function status(msg,kind=''){$('status').className='statusline '+kind;$('status').innerHTML='<span class="tiny-dot"></span> '+esc(msg);}
function tabs(t){if(t==="project"){showProject();document.querySelector(".tabs [data-tab=project]").scrollIntoView({block:"nearest",inline:"nearest"})}if(t==="predict")openPredict();window.scrollTo(0,0);if($('configure'))$('configure').disabled=t==='cleaner'||!dataset;if(t==='lab')openLab();document.querySelectorAll('.tabs button').forEach(b=>{const active=b.dataset.tab===t;b.classList.toggle('active',active);if(active){b.setAttribute('aria-current','page');b.scrollIntoView({block:'nearest',inline:'nearest'})}else b.removeAttribute('aria-current')});document.querySelectorAll('.tab-panel').forEach(p=>p.classList.toggle('hidden',p.id!==t))}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>tabs(b.dataset.tab));
async function req(path,opts){const res=await fetch(path,opts);if(!res.ok){let detail;try{detail=(await res.json()).detail}catch{}throw Error(typeof detail==='string'?detail:'Request failed ('+res.status+')')}return res}
const post=(path,body)=>req(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
function renderPalette(){
 const filter=$('search').value.toLowerCase().trim();
 $('library').innerHTML=['DATA','TRANSFORM','VALIDATE','MODEL'].map(g=>{
  let types=Object.entries(TYPES).filter(([k,v])=>v.group===g&&(v.name+' '+v.sub).toLowerCase().includes(filter));
  return types.length?'<div class="group"><h3>'+g+'</h3>'+types.map(([k,v])=>'<button class="lib-node" data-type="'+k+'" draggable="true" style="--node:'+v.color+'"><span class="pic">'+v.icon+'</span><span><span class="lib-name">'+esc(v.name)+'</span><span class="lib-sub">'+esc(v.sub)+'</span></span></button>').join('')+'</div>':'';
 }).join('');
 document.querySelectorAll('.lib-node').forEach(b=>{b.onclick=e=>{insert(b.dataset.type,defaultIndex(b.dataset.type));if(nodes.find(n=>n.id===selected)?.type===b.dataset.type)visitInspector(e.detail===0)};b.ondragstart=e=>{drag={type:b.dataset.type};e.dataTransfer.setData('text/plain',JSON.stringify(drag));e.dataTransfer.effectAllowed='copy'};b.ondragend=()=>{drag=null;clearDrop()}});
}
function defaultIndex(t){if(t==='cleaner')return nodes[1]?.type==='eda'?2:1;if(t==='select_features'||t==='drop_duplicates'){let i=nodes.findIndex(n=>!['dataset','eda','cleaner','drop_duplicates'].includes(n.type));return i<0?nodes.length:i}let m=nodes.findIndex(n=>n.type==='model'),s=nodes.findIndex(n=>n.type==='split');if(t==='dataset')return 0;if(t==='evaluate')return nodes.length;if(t==='model')return nodes.findIndex(n=>n.type==='evaluate')>=0?nodes.findIndex(n=>n.type==='evaluate'):nodes.length;if(t==='balance')return m>=0?m:nodes.length;if(t==='split')return nodes.findIndex(n=>n.type==='balance')>=0?nodes.findIndex(n=>n.type==='balance'):m>=0?m:nodes.length;return s>=0?s:m>=0?m:nodes.length}
function insert(type,index){if(!TYPES[type])return;if(nodes.some(n=>n.type===type)){selected=nodes.find(n=>n.type===type).id;render();status('This node is already in the workflow. Select it to configure.');return}if(type==='balance'&&models[nodes.find(n=>n.type==='model')?.params.algorithm]?.task!=='classification'){status('Balance classes requires a classifier.','error');return}if(type==='cleaner'||type==='balance')index=defaultIndex(type);if(type==='dataset')index=0;else index=Math.max(1,index);let n=mk(type);nodes.splice(index,0,n);selected=n.id;changed()}
function move(id,index){let old=nodes.findIndex(n=>n.id===id);if(old<0||nodes[old].type==='dataset')return;if(nodes[old].type==='cleaner'){status('Cleaning runs directly after Dataset or Auto EDA.','error');return}let n=nodes.splice(old,1)[0];if(index>old)index--;nodes.splice(Math.max(1,index),0,n);selected=id;changed()}
function changed(keepDecision=false){
 reportId=null;
 if($("aiExport"))$("aiExport").disabled=true;
 if($('stabilityBtn'))$('stabilityBtn').disabled=true;
 if($('reportBtn')){ $('reportBtn').disabled=true;$('reportBtn').textContent='Run again for report' }
 if(!$("project").classList.contains("hidden"))tabs("workflow");
 invalidatePrediction();
 if(!$('splitView').classList.contains('hidden'))tabs('workflow');
 const evaluation=nodes.find(n=>n.type==='evaluate');
 const cleared=evaluation?.params.decision&&keepDecision!==true;
 if(cleared)delete evaluation.params.decision;
 if(!$('threshold').classList.contains('hidden'))tabs('workflow');
 if(!$('cleaner').classList.contains('hidden'))tabs('workflow');if(!$('review').classList.contains('hidden'))tabs('workflow');if(typeof resetLab==='function')resetLab();if(result)$('result-tag').textContent='STALE';render();status(cleared?'Threshold cleared · Workflow changed':'Workflow edited · Run pipeline to evaluate')}
function starter(){nodes=['dataset','eda','impute','encode','scale','split','model','evaluate'].map(mk);if(dataset?.profile.example==='diabetes')nodes.find(n=>n.type==='model').params.algorithm='rf_regressor';selected=nodes[6].id;changed()}
function clearDrop(){document.querySelectorAll('.dropover,.dragover').forEach(e=>e.classList.remove('dropover','dragover'))}
function drop(e,index){e.preventDefault();e.stopPropagation();let d=drag;try{d=d||JSON.parse(e.dataTransfer.getData('text/plain'))}catch{}if(d?.type)insert(d.type,index);else if(d?.id)move(d.id,index);drag=null;clearDrop()}
function descriptor(n){let t=n.type,p=n.params;if(t==='balance')return p.method==='balanced'?'Balanced weights':'No weighting';if(t==='evaluate'&&p.decision)return p.decision.positive+' ≥ '+p.decision.threshold;if(t==='cleaner')return p.rules.length?p.rules.length+' rules':'Configure rules';if(t==='dataset')return dataset?.name||'Import CSV';if(t==='eda')return dataset?dataset.profile.columns+' columns profiled':'Waiting for data';if(t==='impute')return p.numeric+' · mode for text';if(t==='select_features')return p.columns.length?p.columns.length+' selected':'All features';if(t==='scale')return p.method;if(t==='split')return modeName(p.strategy)+' · '+Math.round(p.test_size*100)+'% test';if(t==='model')return models[p.algorithm]?.label||p.algorithm;if(t==='evaluate')return p.cv_folds?'Holdout + '+p.cv_folds+'-fold CV':'Holdout metrics';return TYPES[t].sub}
function renderFlow(){
 let f=$('flow');f.innerHTML=nodes.map((n,i)=>{
 let v=TYPES[n.type];return (i?'<div class="connector" data-index="'+i+'" title="Drop node here"></div>':'')+
 '<div role="button" class="node '+(n.id===selected?'selected':'')+'" data-id="'+n.id+'" data-index="'+i+'" draggable="'+(n.type!=='dataset')+'" tabindex="0" style="--node:'+v.color+'"><span class="node-num">'+String(i+1).padStart(2,'0')+'</span><div class="node-top"><span class="pic">'+v.icon+'</span><span class="node-label">'+esc(v.group)+'</span></div><strong>'+esc(v.name)+'</strong><small title="'+esc(descriptor(n))+'">'+esc(descriptor(n))+'</small></div>'
 }).join('')+'<div class="connector" data-index="'+nodes.length+'"></div><button class="drop-add" data-index="'+nodes.length+'"><b>+</b>Add node</button>';
 f.querySelectorAll('.node').forEach(el=>{el.onclick=e=>{selected=el.dataset.id;render();visitInspector(e.detail===0)};el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();el.click()}};el.ondragstart=e=>{drag={id:el.dataset.id};e.dataTransfer.setData('text/plain',JSON.stringify(drag));e.dataTransfer.effectAllowed='move'};el.ondragend=clearDrop;el.ondragover=e=>{e.preventDefault();el.classList.add('dropover')};el.ondrop=e=>drop(e,Number(el.dataset.index))});
 f.querySelectorAll('.connector,.drop-add').forEach(el=>{el.ondragover=e=>{e.preventDefault();el.classList.add('dropover')};el.ondragleave=()=>el.classList.remove('dropover');el.ondrop=e=>drop(e,Number(el.dataset.index))});f.querySelector('.drop-add').onclick=()=>{$('search').focus();status('Choose a node from the library. Click or drag it to position.')};
 $('canvas').ondragover=e=>e.preventDefault();$('canvas').ondrop=e=>drop(e,nodes.length)
}
function field(label,content,help=''){return '<div class="field"><label>'+esc(label)+'</label>'+content+(help?'<small>'+esc(help)+'</small>':'')+'</div>'}
function select(key,values,value){return '<select data-key="'+esc(key)+'">'+values.map(x=>{let k=Array.isArray(x)?x[0]:x,l=Array.isArray(x)?x[1]:x;return '<option value="'+esc(k)+'" '+(String(k)===String(value)?'selected':'')+'>'+esc(l)+'</option>'}).join('')+'</select>'}
function num(key,val,min,max,step=1){return '<input type="number" data-key="'+esc(key)+'" value="'+esc(val)+'" min="'+min+'" max="'+max+'" step="'+step+'">'}
function visitInspector(keyboard){
 const pane=$('inspect');
 if(keyboard)(pane.querySelector('select,input,button:not(:disabled):not(.infoBtn)')||pane).focus();
 if(innerWidth<=760)pane.scrollIntoView({block:'start'})
}
function renderInspector(){
 let n=nodes.find(n=>n.id===selected);if(!n){$('inspect').innerHTML='<p class="description">Select a node to view its settings.</p>';return}
 let v=TYPES[n.type],p=n.params,body='';
 if(n.type==='dataset'){body='<p class="description">'+(dataset?'Dataset loaded locally into Python memory.':'Upload a CSV or select sample data.')+'</p>';if(dataset)body+='<div class="field"><label>Dataset</label><span class="chip">'+esc(dataset.name)+'</span></div>'+field('Target column',select('target',[['','Select target'],...dataset.profile.fields.map(f=>f.name)],target),'Required for classification and regression; omitted from features.')+'<button class="btn small" id="view-data">View dataset</button> <button class="btn small" id="pick-csv">Upload CSV</button>';}
 if(n.type==='eda')body='<p class="description">Automatically profiles the original data, including missing values, column types, duplicates, IQR outliers and correlations.</p><button class="btn secondary" id="view-data">Open data explorer</button>';
 if(n.type==='cleaner')body='<p class="description">Clean before splitting. Source data stays unchanged.</p><button class="btn primary" id="configure">Configure rules</button><div id="applied"></div>';
 if(n.type==='drop_duplicates')body='<p class="description">Remove identical rows before train/test split so duplicate rows cannot appear in both partitions.</p>';
 if(n.type==='select_features'){let chosen=p.columns.length?p.columns:inputFields().map(f=>f.name).filter(defaultInput)||[]; body=field('Input columns','<div class="checkboxlist">'+(dataset?inputFields().filter(f=>f.name!==target).map(f=>'<label><input type="checkbox" data-col="'+esc(f.name)+'" '+(chosen.includes(f.name)?'checked':'')+'>'+esc(f.name)+'</label>').join(''):'Load a dataset first.')+'</div>','Empty uses eligible defaults. Split keys are excluded. Their calendar fields require explicit selection.')+'<button class="btn primary" onclick="featureReview()">Feature Review</button>';}
 if(n.type==='impute')body=field('Numeric strategy',select('numeric',[['median','Median'],['mean','Mean'],['most_frequent','Most frequent']],p.numeric),'Categorical features use most frequent values. Fit only on training data.');
 if(n.type==='encode')body='<p class="description">One-hot encode categorical inputs. Unseen categories at test time are safely ignored. Numeric features pass through unchanged.</p>';
 if(n.type==='scale')body=field('Method',select('method',[['standard','Standard (z-score)'],['minmax','Min–max'],['robust','Robust (IQR)']],p.method),'Applies to numeric features only.');
 if(n.type==='balance')body=field('Class weights',select('method',[['none','None'],['balanced','Balanced']],p.method),'Classification only · Fit separately on each training fold.')+'<div id="balancePreview" aria-live="polite">Reading training labels…</div>';
 if(n.type==='split')body=splitControls(p);
 if(n.type==='model'){
  body=field('Algorithm','<select data-key="algorithm">'+['classification','regression','clustering'].map(task=>'<optgroup label="'+task.toUpperCase()+'">'+Object.entries(models).filter(([k,v])=>v.task===task).map(([k,v])=>'<option value="'+k+'" '+(k===p.algorithm?'selected':'')+'>'+esc(v.label)+'</option>').join('')+'</optgroup>').join('')+'</select>');
  let task=models[p.algorithm]?.task;
  if(task!=='clustering')body+=field('Target column',select('target',[['','Select target'],...(dataset?.profile.fields.map(f=>f.name)||[])],target),'Target is excluded from features.');
  else body+='<p class="description">Unsupervised learning. Train/Test Split is ignored; choose features in Select features.</p>';
  if(/^(rf_|gb_)/.test(p.algorithm))body+=field('Number of estimators',num('n_estimators',p.n_estimators,10,500));
  if(/^(rf_|tree_|gb_)/.test(p.algorithm))body+=field('Max depth',num('max_depth',p.max_depth,0,30),'0 = default / unlimited.');
  if(['logistic','svc','svr'].includes(p.algorithm))body+=field('Regularization C',num('C',p.C,.0001,1000,.1));
  if(p.algorithm==='ridge')body+=field('Alpha',num('alpha',p.alpha,.0001,10000,.1));
  if(/^knn_/.test(p.algorithm))body+=field('Neighbors',num('n_neighbors',p.n_neighbors,1,100));
  if(['kmeans','agglomerative'].includes(p.algorithm))body+=field('Clusters',num('n_clusters',p.n_clusters,2,30));
  if(p.algorithm==='dbscan')body+=field('Epsilon',num('eps',p.eps,.001,100,.1))+field('Min samples',num('min_samples',p.min_samples,2,200));
 }
 if(n.type==='evaluate')body=field('Extra CV report',select('cv_folds',[[0,'Off'],[3,'3-fold CV'],[5,'5-fold CV']],p.cv_folds),'Optional training CV in Results. Threshold Lab uses its own validation folds.');
 if(n.type==='model')body+='<button class="btn small" id="model-lab">Experiment Lab</button>';
 if(n.type==='evaluate')body+=decisionControls(p)+'<button class="btn small" id="open-results">View results</button>';
 $('inspect').innerHTML='<div class="node-header" style="--node:'+v.color+'"><span class="pic">'+v.icon+'</span><div><h3>'+esc(v.name)+'</h3><small>'+esc(v.sub)+'</small></div></div>'+body+(n.type==='dataset'?'':'<div class="node-actions"><button class="btn small" id="node-prev" title="Move earlier">← Earlier</button><button class="btn small" id="node-next" title="Move later">Later →</button></div><div class="node-actions"><button class="btn small danger" id="delete-node">Remove node</button></div>');
 $('inspect').querySelectorAll('[data-key]').forEach(el=>{
  const label=el.closest('.field')?.querySelector('label');
  if(label){el.id='setting-'+el.dataset.key;label.htmlFor=el.id}
 });
 $('inspect').querySelectorAll('[data-key]').forEach(el=>el.onchange=()=>{let k=el.dataset.key;if(k==='target'){target=el.value}else p[k]=el.type==='number'||k==='cv_folds'?Number(el.value):el.value;changed()});
 $('inspect').querySelectorAll('[data-col]').forEach(el=>el.onchange=()=>{p.columns=[...$('inspect').querySelectorAll('[data-col]:checked')].map(x=>x.dataset.col);changed()});
 addNodeHelp(n);
 if(n.type==='balance')previewBalance();
 if($('showSplit'))$('showSplit').onclick=()=>showSplit();
 if($('configure')){
  $('configure').disabled=!dataset;
  $('configure').onclick=()=>openCleaner(n);
  $('applied').innerHTML=p.rules.map((r,i)=>'<p class="description">'+(i+1)+' · '+esc(r.column)+' / '+esc(ruleNames[r.op])+'</p>').join('');
 }
 if($('policy'))$('policy').onclick=()=>openThreshold(n);
 if($('clearPolicy'))$('clearPolicy').onclick=()=>changed();
 if($('model-lab'))$('model-lab').onclick=()=>tabs('lab');if($('open-results'))$('open-results').onclick=()=>tabs('results');
 if($('pick-csv'))$('pick-csv').onclick=chooseCSV;
 if($('view-data'))$('view-data').onclick=()=>tabs('data');
 if(n.type!=='dataset'){$('delete-node').onclick=()=>{nodes=nodes.filter(x=>x.id!==n.id);selected=nodes[0]?.id;changed()};let i=nodes.indexOf(n);$('node-prev').disabled=i<=1||n.type==='cleaner'||n.type==='balance';$('node-next').disabled=i>=nodes.length-1||n.type==='cleaner'||n.type==='balance';$('node-prev').onclick=()=>move(n.id,i-1);$('node-next').onclick=()=>move(n.id,i+2)}
}
function metrics(entries){return '<div class="summary">'+entries.map(([k,v,help])=>'<div class="metric"><small>'+esc(k)+'</small><b>'+esc(format(v))+'</b>'+(help?'<em>'+esc(help)+'</em>':'')+'</div>').join('')+'</div>'}
function renderOverview(){
 $('overview').innerHTML=dataset?metrics([['Source rows',dataset.profile.rows,'Observations'],['Columns',dataset.profile.columns,'Features & target'],['Missing',dataset.profile.missing,dataset.profile.missing_pct.toFixed(2)+'% of cells'],['Duplicates',dataset.profile.duplicates,'Identical rows']]):'';
 $('dataset-name').textContent=dataset?dataset.name:'Your experiment';
 $('dataset-name').title=dataset?.name||'';
 $('dataset-meta').textContent=dataset?dataset.profile.rows.toLocaleString()+' source rows · '+dataset.profile.columns+' columns':'Import a dataset or use an example to get started.';
 $('run').disabled=!dataset||busy;$('export').disabled=!dataset;
 for (const id of ['replace','pick-csv','sample','unload']) if ($(id)) $(id).disabled=busy;
}
function render(){
 const old=document.activeElement,inside=$('inspect').contains(old);
 renderFlow();renderInspector();renderOverview();
 if(inside){
  const replacement=old.id?$(old.id):[...$('inspect').querySelectorAll('[data-col]')].find(x=>x.dataset.col===old.dataset.col);
  if(replacement&&!replacement.disabled)replacement.focus();
  else $('inspect').focus()
 }
}
function barChart(arr,valueKey='count'){
 if(!arr?.length)return '<p class="description">No observations.</p>';
 let max=Math.max(...arr.map(x=>Math.abs(x[valueKey])),1e-9);
 return arr.map(x=>'<div class="barrow"><span title="'+esc(x.label)+'">'+esc(String(x.label).slice(0,23))+'</span><div class="bartrack"><i style="width:'+Math.min(100,Math.abs(x[valueKey])/max*100)+'%;background:'+(x[valueKey]<0?'#c50016':'var(--accent)')+'"></i></div><em>'+esc(format(x[valueKey]))+'</em></div>').join('')
}
function table(columns,rows){return '<div class="table-wrap"><table><thead><tr>'+columns.map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td class="'+(v==null?'null':'')+'">'+esc(v==null?'NULL':format(v))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function heat(labels,rows,corr=false){return '<div class="table-wrap"><table class="heat"><thead><tr><th></th>'+labels.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map((row,i)=>'<tr><th>'+esc(labels[i])+'</th>'+row.map(v=>'<td style="background:'+((v==null)?'#f5f5f7':corr?(v<0?'rgba(215,0,21,'+(Math.abs(v)*.28+.05)+')':'rgba(36,138,61,'+(Math.abs(v)*.28+.05)+')'):'rgba(0,113,227,'+(.05+.3*v/Math.max(1,...rows.flat()))+')')+'">'+esc(format(v))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function renderEDA(){
 if(!dataset)return;let d=dataset.profile;
 $('eda').innerHTML='<h2>Dataset profile <span class="tag">ORIGINAL DATA</span></h2>'+
 (!d.example?'<p class="description">Only empty fields are missing. NA and NULL stay literal. Set text tokens in Data Cleaning.</p>':'')+
 (d.protected?.length?'<p class="warning">Check mixed values · use Data Cleaning → To text for codes or To number for measurements: '+esc(d.protected.join(', '))+'</p>':'')+metrics([['Rows',d.rows],['Columns',d.columns],['Missing cells',d.missing],['Duplicates',d.duplicates]])+
 '<section class="result-section"><h3>Column health</h3>'+table(['Column','Type','Missing','Missing %','Unique','IQR outliers','Mean','Median','Min','Max'],d.fields.map(f=>[f.name,f.dtype,f.missing,f.missing_pct,f.unique,f.outliers,f.mean,f.median,f.min,f.max]))+'</section>'+
 '<section class="result-section"><h3>Distribution</h3><select id="column-chart" style="color:var(--text);background:var(--panel2);padding:7px;border:1px solid var(--stroke);border-radius:6px">'+d.fields.map(f=>'<option>'+esc(f.name)+'</option>').join('')+'</select><div id="distribution" style="margin-top:15px"></div></section>'+
 (d.correlation.columns.length?'<section class="result-section"><h3>Numeric correlation · Pearson</h3>'+heat(d.correlation.columns,d.correlation.values,true)+'</section>':'')+
 '<section class="result-section"><h3>Data preview · first '+d.preview.rows.length+' rows</h3>'+table(d.preview.columns,d.preview.rows)+'</section>'+
 '<button class="btn secondary" id="download-data">Download source CSV</button>';
 let update=()=>{$('distribution').innerHTML=barChart(d.fields.find(f=>f.name===$('column-chart').value)?.distribution||[])};$('column-chart').onchange=update;update();$('download-data').onclick=()=>location.href='/api/dataset/'+dataset.id+'/csv';
}
function plotScatter(p){let pts=p.points;if(!pts?.length)return '';let x=pts.map(q=>q[0]),y=pts.map(q=>q[1]),minx=Math.min(...x),maxx=Math.max(...x),miny=Math.min(...y),maxy=Math.max(...y),sx=a=>55+(a-minx)/Math.max(1e-9,maxx-minx)*335,sy=b=>215-(b-miny)/Math.max(1e-9,maxy-miny)*178;let colors=['#78e0cb','#c5a4fa','#efbd77','#99b6ff','#ef8a8a','#a2d47f'];let classes=[...new Set(pts.map(q=>q[2]))];return '<svg class="plot" viewBox="0 0 425 250"><line x1="55" y1="215" x2="390" y2="215"/><line x1="55" y1="30" x2="55" y2="215"/>'+pts.map(q=>'<circle cx="'+sx(q[0])+'" cy="'+sy(q[1])+'" r="2.6" fill="'+colors[classes.indexOf(q[2])%colors.length]+'" opacity=".8"/>').join('')+'<text x="220" y="244">'+esc(p.xlabel)+'</text><text x="7" y="20">'+esc(p.ylabel)+'</text><text x="52" y="231">'+esc(format(minx))+'</text><text x="360" y="231">'+esc(format(maxx))+'</text><text x="4" y="42">'+esc(format(maxy))+'</text><text x="4" y="215">'+esc(format(miny))+'</text></svg>'}
function rocPlot(p){let points=p.fpr.map((x,i)=>(45+x*300)+','+(215-p.tpr[i]*180)).join(' ');return '<svg class="plot" viewBox="0 0 380 250"><line x1="45" y1="215" x2="345" y2="215"/><line x1="45" y1="35" x2="45" y2="215"/><line x1="45" y1="215" x2="345" y2="35" stroke-dasharray="6 6"/><polyline points="'+points+'" fill="none" stroke="#78e0cb" stroke-width="3"/><text x="155" y="240">False positive rate</text><text x="5" y="18">True positive rate</text></svg>'}
function renderResults(){
 let r=result;if(!r)return;let p=r.plots;
 $('result').innerHTML='<button id="reportBtn" class="btn" style="float:right;margin-left:6px" onclick="previewReport()" '+(reportId?'>Business report':'disabled>Report unavailable')+'</button>'+(predictionHandle?'<button class="btn primary" style="float:right" onclick="tabs(\'predict\')">Open Predict</button>':'')+'<h2>'+esc(r.model)+' <span class="tag">'+esc(r.task.toUpperCase())+'</span></h2><p class="description">'+r.rows.toLocaleString()+' rows · '+r.features.length+' input features'+(r.train_rows?' · '+r.train_rows+' train / '+r.test_rows+' test':'')+'</p>'+
 (r.split?'<p class="description">'+esc(splitCaption(r.split))+'</p>':'')+(reportId?'<button class="btn" id="aiExport" onclick="exportReview()">Export for AI Review</button> ':'')+(predictionHandle?'<button class="btn" id="stabilityBtn" onclick="openStability()">Feature stability</button>':'<p>Feature stability requires a supervised model.</p>')+business(r)+
 '<div class="chartgrid">'+(p.confusion?'<section class="result-section"><h3>Confusion matrix · actual × predicted</h3>'+heat(p.confusion.labels,p.confusion.values)+'</section>':'')+(p.roc?'<section class="result-section"><h3>ROC curve</h3>'+rocPlot(p.roc)+'</section>':'')+(p.scatter?'<section class="result-section"><h3>'+(r.task==='clustering'?'PCA cluster projection':'Actual vs predicted')+'</h3>'+plotScatter(p.scatter)+'</section>':'')+(p.residuals?'<section class="result-section"><h3>Residual analysis</h3>'+plotScatter(p.residuals)+'</section>':'')+(p.clusters?'<section class="result-section"><h3>Cluster sizes</h3>'+barChart(p.clusters)+'</section>':'')+
 '</div>'+r.warnings.map(w=>'<div class="warning">'+esc(w)+'</div>').join('')
}
$('starter').onclick=starter;$('reset').onclick=()=>{nodes=[mk('dataset')];selected=nodes[0].id;changed()};$('search').oninput=renderPalette;
$('run').onclick=async()=>{const original=JSON.stringify(cfg()),started=performance.now();busy=true;renderOverview();tabs('workflow');status('Training in Python…','busy');try{const response=await post('/api/run',cfg());const incoming=await response.json();if(original!==JSON.stringify(cfg()))return status('Workflow changed · Run again');invalidatePrediction();predictionHandle=response.headers.get('X-Prediction-Handle');reportId=response.headers.get('X-Report');result=incoming;recordRun(incoming,(performance.now()-started)/1000);renderResults();$('result-tag').textContent='READY';status('Pipeline complete · Held-out results ready');tabs('results');$('reportBtn')?.focus()}catch(e){status(e.message,'error');$('status').focus()}finally{busy=false;renderOverview()}};
$('export').onclick=async()=>{try{const blob=await(await post('/api/notebook',cfg())).blob();const a=document.createElement('a');let url=URL.createObjectURL(blob);a.href=url;a.download='visual-ml-workflow.ipynb';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);status('Notebook exported · Download source CSV from Data explorer')}catch(e){status(e.message,'error');tabs('workflow')}};

async function previewReport(){
 const id=reportId;
 if(!id||busy)return;
 try{
  const html=await(await post('/api/report/'+id,cfg())).text();
  if(reportId!==id||busy)return;
  const url=URL.createObjectURL(new Blob([html],{type:'text/html'}));
  const modal=document.createElement('dialog');
  modal.setAttribute('aria-label','Business report');
  modal.style='width:min(960px,92vw);border:0;border-radius:14px;padding:16px';
  modal.innerHTML='<button class="btn" style="float:right">Close</button><a class="btn primary" download="Business-report.html">Download HTML</a> <small>Open file → Print → Save as PDF</small><p>Review column names and class labels before sharing.</p><iframe title="Report preview" sandbox style="width:100%;height:68vh;border:1px solid #ddd"></iframe>';
  modal.querySelector('a').href=url;
  modal.querySelector('iframe').src=url;
  modal.querySelector('button').onclick=()=>modal.close();
  modal.onclose=()=>{modal.remove();setTimeout(()=>URL.revokeObjectURL(url),5000)};
  document.body.append(modal);modal.showModal()
 }catch(err){status(err.message,'error')}
}

// Mark connectors that lead to a wrapped card, without moving the drop targets.
function markTurns(){
 for(const link of $('flow').querySelectorAll('.connector')){
  const next=link.nextElementSibling;
  link.classList.toggle('turn',!!next && next.getBoundingClientRect().top>link.getBoundingClientRect().bottom);
 }
}
new ResizeObserver(markTurns).observe($('flow'));
new MutationObserver(markTurns).observe($('flow'),{childList:true});

async function exportReview(){
 const id=reportId,btn=$('aiExport');
 if(!id||busy)return;
 btn.disabled=true;
 try{
  const data=await(await post('/api/markdown/'+id,cfg())).blob();
  if(reportId!==id||busy)return;
  const a=document.createElement('a');
  a.download='AI-review.md';a.href=URL.createObjectURL(data);a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000)
 }catch(e){btn.textContent=e.message}
 finally{if(id===reportId)btn.disabled=false}
}
