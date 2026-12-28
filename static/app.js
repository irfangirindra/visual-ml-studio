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
let dataset=null,models={},nodes=[],selected=null,target='',result=null,busy=false;
let nodeSequence=0;
const newNodeId=()=>'node-'+(++nodeSequence);
const mk=t=>({id:newNodeId(),type:t,params:JSON.parse(JSON.stringify(TYPES[t].params))});
const cfg=()=>({dataset:dataset?.id,target:target||null,nodes:nodes.map(({type,params})=>({type,params}))});
function status(msg,kind=''){$('status').className='statusline '+kind;$('status').innerHTML='<span class="tiny-dot"></span> '+esc(msg);}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>tabs(b.dataset.tab));
async function req(path,opts){const res=await fetch(path,opts);if(!res.ok){let detail;try{detail=(await res.json()).detail}catch{}throw Error(typeof detail==='string'?detail:'Request failed ('+res.status+')')}return res}
const post=(path,body)=>req(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
function changed(keepDecision=false){
 reportId=null;
 if(!$("project").classList.contains("hidden"))tabs("workflow");
 invalidatePrediction();

 const evaluation=nodes.find(n=>n.type==='evaluate');
 const cleared=evaluation?.params.decision&&keepDecision!==true;
 if(cleared)delete evaluation.params.decision;
 if(!$('threshold').classList.contains('hidden'))tabs('workflow');
 if(!$('review').classList.contains('hidden'))tabs('workflow');
 resetLab();
 if(result){
  result=null;
  $('result').innerHTML='<div class="empty"><h2>Workflow changed</h2><p>Run the pipeline again for updated results.</p></div>';
 }
 render();status(cleared?'Threshold cleared · Workflow changed':'Workflow edited · Run pipeline to evaluate')}
function starter(){nodes=['dataset','eda','impute','encode','scale','split','model','evaluate'].map(mk);if(dataset?.profile.example==='diabetes')nodes.find(n=>n.type==='model').params.algorithm='rf_regressor';selected=nodes[0].id;changed()}
function field(label,content,help=''){return '<div class="field"><label>'+esc(label)+'</label>'+content+(help?'<small>'+esc(help)+'</small>':'')+'</div>'}
function select(key,values,value){return '<select data-key="'+esc(key)+'">'+values.map(x=>{let k=Array.isArray(x)?x[0]:x,l=Array.isArray(x)?x[1]:x;return '<option value="'+esc(k)+'" '+(String(k)===String(value)?'selected':'')+'>'+esc(l)+'</option>'}).join('')+'</select>'}
function num(key,val,min,max,step=1){return '<input type="number" data-key="'+esc(key)+'" value="'+esc(val)+'" min="'+min+'" max="'+max+'" step="'+step+'">'}
function renderInspector(){
 let n=nodes.find(n=>n.id===selected);if(!n){$('inspect').innerHTML='<p class="description">Choose a preparation step.</p>';return}
 let v=TYPES[n.type],p=n.params,body='';
 if(n.type==='cleaner')body='<div id="ruleEditor"></div>';
 if(n.type==='drop_duplicates')body='<p>Remove identical rows after cleaning and before selecting inputs.</p>';
 if(n.type==='select_features'){
  const fields=inputFields();
  const chosen=p.columns.length?p.columns:fields.map(f=>f.name).filter(defaultInput);
  const options=fields.map(f=>'<label><input type="checkbox" data-col="'+esc(f.name)+'" '+(chosen.includes(f.name)?'checked':'')+'>'+esc(f.name)+'</label>');
  body=field('Input columns','<div class="checkboxlist">'+options.join('')+'</div>',
   'Empty uses eligible defaults. Split keys are excluded. Their calendar fields require explicit selection.');
  body+=target&&currentTask()!=='clustering'?'<button class="btn" onclick="featureReview()">Feature Review</button>':
   '<p class="description">Feature Review needs a supervised model and target. Choose them in Model.</p>';
 }
 if(n.type==='impute')body=field('Numeric strategy',select('numeric',[['median','Median'],['mean','Mean'],['most_frequent','Most frequent']],p.numeric),'Categorical inputs use the most frequent value.');
 if(n.type==='encode')body='<p class="description">One-hot encode categorical inputs. Unseen categories at test time are safely ignored. Numeric features pass through unchanged.</p>';
 if(n.type==='scale')body=field('Method',select('method',[['standard','Standard (z-score)'],['minmax','Min–max'],['robust','Robust (IQR)']],p.method),'Applies to numeric features only.');
 if(n.type==='split')body='<p>Reserve rows for a final test. For future events choose Chronological. For repeat customers, group by ID.</p>'+targetControl()+splitControls(p)+'<div id="splitView"></div>';
 if(n.type==='model'){
  const task=currentTask();
  body=field('Task',select('task',[['classification','Classification'],['regression','Regression'],['clustering','Clustering']],task),'Predict a label with classification, an amount with regression, or find groups with clustering.')
   +targetControl()+field('Algorithm',select('algorithm',Object.entries(models).filter(([,m])=>m.task===task).map(([key,m])=>[key,m.label]),p.algorithm));
  if(task==='clustering')body+='<p class="description">Split skipped. Clusters describe all prepared rows. No holdout or prediction scores.</p>';
  if(/^(rf_|gb_)/.test(p.algorithm))body+=field('Number of estimators',num('n_estimators',p.n_estimators,10,500));
  if(/^(rf_|tree_|gb_)/.test(p.algorithm))body+=field('Max depth',num('max_depth',p.max_depth,0,30),'0 = default / unlimited.');
  if(['logistic','svc','svr'].includes(p.algorithm))body+=field('Regularization C',num('C',p.C,.0001,1000,.1));
  if(p.algorithm==='ridge')body+=field('Alpha',num('alpha',p.alpha,.0001,10000,.1));
  if(/^knn_/.test(p.algorithm))body+=field('Neighbors',num('n_neighbors',p.n_neighbors,1,100));
  if(['kmeans','agglomerative'].includes(p.algorithm))body+=field('Clusters',num('n_clusters',p.n_clusters,2,30));
  if(p.algorithm==='dbscan')body+=field('Epsilon',num('eps',p.eps,.001,100,.1))+field('Min samples',num('min_samples',p.min_samples,2,200));
 }
 if(n.type==='model'&&currentTask()!=='clustering'){
  if(currentTask()==='classification'){
   const ok=canWeight(p.algorithm);
   body+=field('Class weights',select('weight',[['none','None'],['balanced','Balanced']],step('balance')?.params.method||'none'),
    ok?'Balanced gives rare classes more weight in each training fold. Check for extra false alerts.':'Available with Logistic Regression, Random Forest, Decision Tree and SVC.');
   if(step('balance'))body+='<div id="balancePreview" aria-live="polite"></div>';
  }

 }
 if(n.type==='evaluate'){
  if(currentTask()!=='clustering'){
   body=field('Extra training CV report',select('cv_folds',[[0,'Off'],[3,'3-fold CV'],[5,'5-fold CV']],p.cv_folds),'Optional. The final test stays separate.');
   if(currentTask()==='classification')body+=decisionControls(p);
   if(predictionHandle)body+='<button class="btn primary" onclick="tabs(\'predict\')">Predict or score a CSV</button>';
  }else body='<p>Cluster metrics describe the fitted data. There is no held-out score.</p>';
 }
 const lab=n.type==='model'&&currentTask()!=='clustering'?'<button class="btn" id="model-lab">Experiment Lab</button>':'';
 $('inspect').innerHTML=(stage==='prepare'?'':'<h3>'+esc(TYPES[n.type].name)+lab+'</h3>')+body;
 $('inspect').querySelectorAll('[data-key]').forEach(el=>{
  const label=el.closest('.field')?.querySelector('label');
  if(label){el.id='setting-'+el.dataset.key;label.htmlFor=el.id}
 });
 $('inspect').querySelectorAll('[data-key]').forEach(el=>el.onchange=()=>updateSetting(el,n));
 if($('setting-weight'))$('setting-weight').disabled=!canWeight(p.algorithm);
 $('inspect').querySelectorAll('[data-col]').forEach(el=>el.onchange=()=>{p.columns=[...$('inspect').querySelectorAll('[data-col]:checked')].map(x=>x.dataset.col);changed()});
 addNodeHelp(n);
 if($('balancePreview'))previewBalance();
 if($('showSplit')){
  $('showSplit').disabled=!target;
  $('showSplit').onclick=showSplit;
  summarizeSplit($('partitionCounts'));
 }
 if(n.type==='cleaner')openCleaner(n);
 if($('policy'))$('policy').onclick=()=>openThreshold(n);
 if($('clearPolicy'))$('clearPolicy').onclick=()=>changed();
 if($('model-lab'))$('model-lab').onclick=()=>tabs('lab');
}
function metrics(entries){return '<div class="summary">'+entries.map(([k,v,help])=>'<div class="metric"><small>'+esc(k)+'</small><b>'+esc(format(v))+'</b>'+(help?'<em>'+esc(help)+'</em>':'')+'</div>').join('')+'</div>'}
function renderOverview(){
 $('dataset-name').textContent=dataset?dataset.name:'Your experiment';
 $('dataset-name').title=dataset?.name||'';
 $('dataset-meta').textContent=dataset?dataset.profile.rows.toLocaleString()+' source rows · '+dataset.profile.columns+' columns':'Import a dataset or use an example to get started.';
 $('run').disabled=!dataset||busy;$('export').disabled=!dataset;
 for (const id of ['replace','pick-csv','sample','unload']) if ($(id)) $(id).disabled=busy;
}
function render(){
 const old=document.activeElement,inside=$('inspect').contains(old);
 renderStage();renderOverview();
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
 $('result').innerHTML='<button id="reportBtn" class="btn" style="float:right;margin-left:6px" onclick="previewReport()" '+(reportId?'>Business report':'disabled>Report unavailable')+'</button>'+'<h2>'+esc(r.model)+' <span class="tag">'+esc(r.task.toUpperCase())+'</span></h2><p class="description">'+r.rows.toLocaleString()+' rows · '+r.features.length+' input features'+(r.train_rows?' · '+r.train_rows+' train / '+r.test_rows+' test':'')+'</p>'+
 (r.split?'<p class="description">'+esc(splitCaption(r.split))+'</p>':'')+(reportId?'<button class="btn" id="aiExport" onclick="exportReview()">Export for AI Review</button> ':'')+(predictionHandle?'<button class="btn" id="stabilityBtn" onclick="openStability()">Feature stability</button>':'<p>Feature stability requires a supervised model.</p>')+business(r)+
 '<div class="chartgrid">'+(p.confusion?'<section class="result-section"><h3>Confusion matrix · actual × predicted</h3>'+heat(p.confusion.labels,p.confusion.values)+'</section>':'')+(p.roc?'<section class="result-section"><h3>ROC curve</h3>'+rocPlot(p.roc)+'</section>':'')+(p.scatter?'<section class="result-section"><h3>'+(r.task==='clustering'?'PCA cluster projection':'Actual vs predicted')+'</h3>'+plotScatter(p.scatter)+'</section>':'')+(p.residuals?'<section class="result-section"><h3>Residual analysis</h3>'+plotScatter(p.residuals)+'</section>':'')+(p.clusters?'<section class="result-section"><h3>Cluster sizes</h3>'+barChart(p.clusters)+'</section>':'')+
 '</div>'+r.warnings.map(w=>'<div class="warning">'+esc(w)+'</div>').join('');
 $('classPerformance')?.append(infoButton('precision','precision and recall'));
 $('importanceHeading')?.append(infoButton('importance','feature importance'));
}
$('run').onclick=async()=>{
 if(!canLeaveAnalysis())return;
 const draft=nodes.find(n=>n.draft);
 if(draft){
  goStage('prepare','cleaner');visitInspector(true);
  $('draftState').textContent='Apply or cancel your draft before running.';
  return;
 }
 const original=JSON.stringify(cfg()),started=performance.now();
 busy=true;renderOverview();
 if(!$('review').classList.contains('hidden')||!$('threshold').classList.contains('hidden'))tabs('workflow');
 status('Training in Python…','busy');
 try{const response=await post('/api/run',cfg());const incoming=await response.json();if(original!==JSON.stringify(cfg()))return status('Workflow changed · Run again');invalidatePrediction();predictionHandle=response.headers.get('X-Prediction-Handle');reportId=response.headers.get('X-Report');result=incoming;recordRun(incoming,(performance.now()-started)/1000);renderResults();status(incoming.split?'Holdout results ready':'Cluster results ready');goStage('evaluate');$('reportBtn')?.focus()}catch(e){status(e.message,'error');
 const model=nodes.find(n=>n.type==='model');
 if(original===JSON.stringify(cfg())&&!target&&model&&models[model.params.algorithm]?.task!=='clustering'&&/target/i.test(e.message)){
  goStage('model');
  const field=$('setting-target');
  field.setAttribute('aria-invalid','true');
  field.insertAdjacentHTML('afterend','<span class="targetError" role="alert">Choose a target column.</span>');
  field.focus()
 }else if(original===JSON.stringify(cfg())&&e.message.includes('500 categories')){
  goStage('prepare',step('select_features')?'select_features':undefined);
  $('edit-select_features').focus();
 }else $('status').focus()}finally{busy=false;renderOverview()}};
$('export').onclick=async()=>{try{const blob=await(await post('/api/notebook',cfg())).blob();const a=document.createElement('a');let url=URL.createObjectURL(blob);a.href=url;a.download='visual-ml-workflow.ipynb';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);status('Notebook exported · Download source CSV from Load')}catch(e){status(e.message,'error')}};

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
