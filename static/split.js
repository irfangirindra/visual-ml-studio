function modeName(mode){
 return ({time:'Chronological',group:'Grouped',random:'Random'})[mode]||'Random'
}
function splitKey(){
 const s=nodes.find(n=>n.type==='split')?.params;
 return s?.strategy&&s.strategy!=='random'?s.key:null
}
function defaultInput(c){
 const k=splitKey();
 const date=k&&nodes.find(n=>n.type==='cleaner')?.params.rules.some(r=>r.op==='date'&&r.column===k);
 return c!==target&&c!==k&&!(date&&['year','month','weekday'].some(x=>c===k+'_'+x))
}
function splitCaption(d){
 return modeName(d.strategy)+(d.key?' · '+d.key:'')+(d.strategy==='time'?' · UTC days':d.strategy==='group'?' · '+d.overlap+' shared groups':'')
}
function splitControls(p){
 const mode=p.strategy||'random';
 const cols=(dataset?.profile.fields||[]).filter(f=>f.name!==target).map(f=>[f.name,f.name]);
 const help=mode==='time'?'ISO dates or timestamps. Latest UTC days stay together.':mode==='group'?'Whole IDs stay together. Class balance is approximate.':'Stratified for classification.';
 return '<p id="partitionCounts" role="status">Checking split…</p>'+field('Strategy',select('strategy',[['random','Random'],['time','Chronological'],['group','Group by ID']],mode),help)+
 (mode==='random'?'':field(mode==='group'?'Group ID':'Date or timestamp',select('key',[['','Choose column'],...cols],p.key),'After cleaning · excluded from model inputs.'))+
 field('Test fraction',num('test_size',p.test_size,.1,.5,.05),'Requested share · actual size can vary.')+
 field('Seed',num('seed',p.seed,0,999999),mode==='time'?'Model only. Dates define the split.':'Repeatable holdout and model.')+
 '<button class="btn primary" id="showSplit">Preview split</button>'
}
// Use actual row counts after applied cleaning and exclusions. No model is fitted.
async function summarizeSplit(box){
 if(!nodes.some(n=>n.type==='model')){box.textContent='Add ML model to see split counts.';return}
 if(!target){box.textContent='Choose a target to see split counts.';return}
 const request=cfg();
 try{
  const data=await(await post('/api/split-preview',{...request,folds:3})).json();
  if(box.isConnected)box.textContent=data.train.toLocaleString()+' training rows · '+data.test.toLocaleString()+' held out';
 }catch(e){
  if(box.isConnected)box.textContent=e.message;
 }
}
function showSplit(){
 tabs('splitView');
 const pane=$('splitView'),snapshot=JSON.stringify(cfg());
 pane.innerHTML=`<div class="labhead"><h2>Split preview</h2><button class="btn" onclick="tabs('workflow')">Back to workflow</button></div>
 <div id="splitDetails" role="status"></div>
 <div class="labhead"><h3>Training validation</h3><label>Preview folds <select id="previewFolds">${[2,3,4,5].map(k=>'<option>'+k+'</option>').join('')}</select></label></div>
 <div id="foldDetails"></div>`;
 const count=$('previewFolds'),detail=$('splitDetails'),fold=$('foldDetails');
 count.value=nodes.find(n=>n.type==='evaluate')?.params.cv_folds||3;
 let revision=0;
 async function refresh(){
  const id=++revision;
  detail.textContent='Checking boundaries…';fold.innerHTML='';
  try{
   const d=await(await post('/api/split-preview',{...cfg(),folds:+count.value})).json();
   if(id!==revision||!detail.isConnected||JSON.stringify(cfg())!==snapshot)return;
   const time=d.strategy==='time',group=d.strategy==='group';
   const range=(r,k)=>time?r[k+'_range'].join(' → '):group?r[k+'_groups']+' groups':'';
   const coverage=d.validation?.reduce((n,r)=>n+r.test,0);
   function bar(a,b,total){
    return `<div class="splitBar"><i style="width:${100*a/total}%"></i><i style="width:${100*b/total}%"></i></div>`
   }
   detail.innerHTML=`<p>${esc(splitCaption(d))} · ${d.train+d.test} rows after preparation · Requested test ${pct(d.requested)}</p>
   <div class="labbox"><div class="segments"><div><small>Train · ${pct(d.train/(d.train+d.test))}</small><b>${d.train} rows</b>${range(d,'train')}</div><div><small>Test · ${pct(d.test/(d.train+d.test))}</small><b>${d.test} rows</b>${range(d,'test')}</div></div>
   ${bar(d.train,d.test,d.train+d.test)}</div>
   <p>${time?'Last training day precedes the first test day. Repeated entities can span periods.':group?'Group overlap checked. This strategy does not enforce date order.':'Shuffled holdout.'} ${d.key?'The split key is excluded.':''}</p>
   ${d.classes?table(['Class','Train','Test'],d.classes.map(x=>[x.label,x.train,x.test])):''}`;
   if(d.warning){fold.innerHTML='<p class="warning">'+esc(d.warning)+'</p>';return}
   fold.innerHTML=`<p>${time?'Expanding windows · '+(d.train-coverage)+' initial training-only rows':group?'Whole groups · No overlap within folds':'Shuffled folds'} · ${coverage} of ${d.train} rows validated</p>
    ${d.validation.map((r,i)=>`<div class="foldLine"><b>Fold ${i+1}</b><div>${bar(r.train,r.test,d.train)}<div class="segments"><span>Train ${r.train} &nbsp; ${range(r,'train')}</span><span>Validate ${r.test} &nbsp; ${range(r,'test')}</span></div></div></div>`).join('')}
    <small>Preview only. Experiment Lab and Evaluate use their own fold counts. The final test set stays separate.</small>`
  }catch(e){if(id===revision)detail.textContent=e.message}
 }
 count.onchange=refresh;refresh()
}
