// The stored pipeline remains the portable execution format. Only enabled steps
// enter cfg(). Disabled settings live in memory for this dataset only.
const order=['dataset','eda','cleaner','drop_duplicates','select_features','impute','encode','scale','split','balance','model','evaluate'];
const optional=order.slice(2,8);
const step=type=>nodes.find(n=>n.type===type);
const currentTask=()=>models[step('model')?.params.algorithm]?.task;
const canWeight=key=>['logistic','rf_classifier','tree_classifier','svc'].includes(key);
const pane=document.querySelector('.main');
const savedSteps=new Map();
let stage='load',analysisDirty=false,returnTop=0;
function resetWorkspace(){
 stage='load';analysisDirty=false;returnTop=pane.scrollTop=0;
 savedSteps.clear();
}
function enable(type){
 if(step(type))return step(type);
 const item=savedSteps.get(type)||mk(type);
 const i=nodes.findIndex(n=>order.indexOf(n.type)>order.indexOf(type));
 nodes.splice(i<0?nodes.length:i,0,item);
 savedSteps.delete(type);
 return item;
}
function disable(type){
 const item=step(type);
 if(!item)return;
 savedSteps.set(type,item);
 nodes.splice(nodes.indexOf(item),1);
}
function ensureStages(){
 enable('evaluate');
 if(currentTask()!=='clustering')enable('split');
}
function canLeaveAnalysis(){
 if(analysisDirty&&!confirm('Discard the unapplied changes in this view?'))return false;
 analysisDirty=false;
 return true;
}
function tabs(t){
 const from=document.querySelector('.tab-panel:not(.hidden)')?.id;
 if(t!==from&&!canLeaveAnalysis())return false;
 if(from==='workflow')returnTop=pane.scrollTop;
 if(t==='project')showProject();
 if(t==='predict')openPredict();
 if(t==='lab')openLab();
 document.querySelectorAll('.tabs button').forEach(b=>b.classList.toggle('active',b.dataset.tab===t));
 document.querySelectorAll('.tab-panel').forEach(p=>p.classList.toggle('hidden',p.id!==t));
 $('results').classList.toggle('hidden',t!=='workflow'||stage!=='evaluate');
 markStage();
 checkTables();
 if(t!==from){
  pane.scrollTop=t==='workflow'?returnTop:0;
  if(t==='workflow')focusCard();
  else if(['threshold','review'].includes(t)){
   $(t).tabIndex=-1;$(t).focus({preventScroll:true});
  }
 }
 return true;
}
function markStage(){
 const view=document.querySelector('.tab-panel:not(.hidden)')?.id;
 for(const b of document.querySelectorAll('[data-stage]')){
  const key=b.dataset.stage;
  if(key===stage&&['workflow','data','threshold','review'].includes(view))b.setAttribute('aria-current','step');
  else b.removeAttribute('aria-current');
  b.disabled=key==='split'&&currentTask()==='clustering';
  if(key==='split')b.lastChild.textContent=b.disabled?'Skipped':'Split';
 }
 for(const key of ['lab','predict'])document.querySelector('[data-tab='+key+']').disabled=currentTask()==='clustering';
}
function goStage(key,type){
 if(!dataset||!canLeaveAnalysis())return;
 if(key==='split'&&currentTask()==='clustering')key='model';
 stage=key;
 const n=key==='prepare'?step(type)||nodes.find(x=>x.id===selected&&optional.includes(x.type)):step(key);
 selected=n?.id||null;
 tabs(key==='load'?'data':'workflow');
 renderStage();pane.scrollTop=0;
}
for(const b of document.querySelectorAll('[data-stage]'))b.onclick=()=>goStage(b.dataset.stage);
$('prepareNext').onclick=()=>goStage('prepare');
function resetSettings(){
 if(busy||!confirm('Reset the workflow to its defaults? This clears settings, drafts and live results. Your dataset and run history stay available.'))return;
 savedSteps.clear();labPrefs=null;target=dataset.target||'';
 starter();goStage('prepare');status('Default settings restored');
 focusCard();
}
function focusCard(){
 const n=nodes.find(x=>x.id===selected);
 const el=$('edit-'+n?.type)||document.querySelector('[aria-current=step]');
 el?.focus({preventScroll:true});
}
function visitInspector(keyboard){
 if(keyboard)($('inspect').querySelector('select,input,button:not(.infoBtn)')||$('inspect')).focus();
}
function updateDraftLabel(n){
 const label=$('summary-cleaner');
 if(label)label.textContent=n.draft?'Draft · Apply or cancel':n.params.rules.length+' applied';
}
function renderStage(){
 markStage();
 checkTables();
 const box=$('flow'),settings=$('inspect');
 $('workflow').dataset.stageView=stage;
 $('settings').append(settings);
 box.replaceChildren();settings.replaceChildren();
 $('results').classList.toggle('hidden',stage!=='evaluate'||$('workflow').classList.contains('hidden'));
 const action=$('stageAction');
 action.replaceChildren();
 if(stage==='load')return;
 if(stage==='prepare'||stage==='split'){
  const next=stage==='prepare'&&currentTask()!=='clustering'?'split':'model';
  const button=document.createElement('button');
  button.className='btn';button.id='continueStage';
  button.textContent=next==='split'?'Continue to Split':'Continue to Model';
  button.onclick=()=>{
   goStage(next);
   const first=next==='split'?$('setting-target'):$('setting-task');
   first?.focus({preventScroll:true});
  };
  action.append(button);
 }
 if(stage==='model')action.textContent=currentTask()==='clustering'?
  'Run pipeline to see groups and their sizes.':
  'Compare models in Experiment Lab or use Run pipeline for final test results.';
 if(stage==='prepare'){
  box.innerHTML='<button class="btn small" id="resetSettings">Reset settings</button><h2>Prepare</h2><p>Check optional steps to enable them. Select a name to edit.</p>';
  $('resetSettings').onclick=resetSettings;
  for(const key of optional){
   const item=step(key),active=item&&item.id===selected;
   const row=document.createElement('div');
   row.className='prepRow'+(active?' editing':'');
   const id='use-'+key;
   row.innerHTML='<label><input type="checkbox" id="'+id+'" aria-label="Enable '+TYPES[key].name+'" '+(item?'checked':'')+'></label>'+
    '<button id="edit-'+key+'" aria-controls="inspect" aria-expanded="'+!!active+'">'+TYPES[key].name+
    '<small id="summary-'+key+'">'+TYPES[key].sub+'</small></button>';
   box.append(row);
   if(key==='cleaner'&&item)updateDraftLabel(item);
   $(id).onchange=e=>{
    if(!e.target.checked&&item?.draft){
     if(!confirm('Disable cleaning and discard its draft? Applied rules will be kept until you change datasets.')){
      e.target.checked=true;return;
     }
     delete item.draft;
    }
    if(e.target.checked)selected=enable(key).id;
    else{disable(key);if(active)selected=null}
    changed();$(id).focus();
    if(e.target.checked)$('edit-'+key).scrollIntoView({block:'nearest'});
   };
   $('edit-'+key).onclick=()=>{
    if(!item)$(id).click();
    else{selected=active?null:item.id;renderStage()}
    $('edit-'+key).focus();
   };
   if(active)row.after(settings);
  }
  const note=document.createElement('p');
  note.textContent=currentTask()==='clustering'?'Transforms fit on the prepared rows for clustering.':'Imputation, encoding and scaling fit on training rows only, separately in each validation fold.';
  box.append(note);
  if(!box.contains(settings))return;
 }
 renderInspector();
}
function targetControl(){
 return field(currentTask()==='clustering'?'Excluded target (optional)':'Target column (required)',select('target',[['',currentTask()==='clustering'?'None':'Select target'],...dataset.profile.fields.map(f=>f.name)],target),currentTask()==='clustering'?'Leave blank to use all eligible columns.':'Choose the outcome you want to predict. Studio removes it from the inputs.');
}
function updateSetting(el,n){
 const k=el.dataset.key,value=el.value;
 if(k==='target')target=value;
 else if(k==='weight'){
  if(value==='none')disable('balance');
  else enable('balance').params.method=value;
 }else if(k==='task'||k==='algorithm'){
  const old=currentTask(),previous=n.params.algorithm;
  const algorithm=k==='task'?{classification:'rf_classifier',regression:'rf_regressor',clustering:'kmeans'}[value]:value;
  n.params.algorithm=algorithm;
  if(!canWeight(algorithm)&&step('balance')){
   if(step('balance').params.method==='balanced'&&!confirm('This choice does not support balanced class weights. Turn weights off and continue?')){
    n.params.algorithm=previous;render();return;
   }
   disable('balance');
  }
  if(currentTask()==='clustering'&&old!=='clustering'){
   const seed=step('split')?.params.seed;
   disable('split');
   // Keep the seed for reproducibility without applying a holdout.
   const split=mk('split');split.params.seed=seed??42;
   nodes.splice(nodes.indexOf(n),0,split);
  }else if(old==='clustering'&&currentTask()!=='clustering'&&savedSteps.has('split')){
   if(step('split'))nodes.splice(nodes.indexOf(step('split')),1);
   enable('split');
  }
  ensureStages();
 }else{
  if(el.type==='number'&&(!value||el.validity.rangeUnderflow||el.validity.rangeOverflow)){
   el.value=n.params[k];status('Enter a value between '+el.min+' and '+el.max+'. Previous setting kept.','error');return;
  }
  n.params[k]=el.type==='number'||k==='cv_folds'?Number(value):value;
  if(k==='strategy')n.params.key='';
 }
 changed();
}
for(const id of ['review','threshold'])$(id).addEventListener('keydown',e=>{
 if(e.key==='Escape'){e.preventDefault();tabs('workflow')}
});
window.addEventListener('beforeunload',e=>{
 if(analysisDirty||nodes.some(n=>n.draft)){e.preventDefault();e.returnValue=true}
});

// Let keyboard users reach horizontally scrollable tables. Show the cue only
// when the rendered columns exceed the available width.
let tableFrame=0;
function checkTables(){
 if(tableFrame)return;
 tableFrame=requestAnimationFrame(()=>{
  tableFrame=0;
  for(const box of pane.querySelectorAll('.table-wrap')){
   if(!box.clientWidth)continue;
   const wide=box.scrollWidth>box.clientWidth+1;
   box.classList.toggle('wideTable',wide);
   if(wide){
    box.tabIndex=0;
    box.setAttribute('aria-label','Scrollable table. Use the left and right arrow keys.');
   }else{
    box.removeAttribute('tabindex');box.removeAttribute('aria-label');
   }
  }
 });
}
new MutationObserver(checkTables).observe(pane,{childList:true,subtree:true});
window.addEventListener('resize',checkTables);
