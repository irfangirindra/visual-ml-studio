// The canvas and Inspector scroll independently. Only evidence views leave Workflow.
const canvasPane=document.querySelector('.main');
const editor=document.querySelector('.inspector');
const compact=matchMedia('(max-width:850px)');
let canvasTop=0, inspectorTop=0, analysisDirty=false;

function resetWorkspace(){
 canvasTop=inspectorTop=0;
 analysisDirty=false;
 canvasPane.scrollTop=editor.scrollTop=0;
 document.body.classList.remove('editor-closed');
}
function canReset(){
 return !nodes.some(n=>n.draft)||confirm('Replace the workflow and discard the cleaning draft?');
}
function canLeaveAnalysis(){
 if(analysisDirty&&!confirm('Discard the unapplied changes in this view?'))return false;
 analysisDirty=false;
 return true;
}
function tabs(t){
 const from=document.querySelector('.tab-panel:not(.hidden)')?.id;
 if(t!==from&&!canLeaveAnalysis())return false;
 if(from==='workflow'){
  canvasTop=canvasPane.scrollTop;
  inspectorTop=editor.scrollTop;
 }
 if(t==='project')showProject();
 if(t==='predict')openPredict();
 if(t==='lab')openLab();
 document.querySelectorAll('.tabs button').forEach(b=>{
  const active=b.dataset.tab===t;
  b.classList.toggle('active',active);
  if(active)b.setAttribute('aria-current','page');
  else b.removeAttribute('aria-current');
 });
 document.querySelectorAll('.tab-panel').forEach(p=>p.classList.toggle('hidden',p.id!==t));
 if(t!==from){
  window.scrollTo(0,0);
  canvasPane.scrollTop=t==='workflow'?canvasTop:0;
  if(t==='workflow'){
   editor.scrollTop=inspectorTop;
   focusCard();
  }
  else if(['splitView','threshold','review'].includes(t)){
   const pane=$(t);
   pane.tabIndex=-1;
   pane.focus({preventScroll:true});
  }
 }
 document.querySelector('.tabs .active')?.scrollIntoView({block:'nearest',inline:'nearest'});
 return true;
}
function focusCard(){
 const card=$('flow').querySelector('.selected');
 if(!card)return;
 card.focus({preventScroll:true});
 card.scrollIntoView({block:'nearest',inline:'nearest'});
}
function visitInspector(keyboard){
 document.body.classList.remove('editor-closed');
 editor.scrollTop=0;
 const card=$('flow').querySelector('.selected');
 card?.scrollIntoView({block:'nearest',inline:'nearest'});
 const control=$('inspect').querySelector('select,input,button:not(:disabled):not(.infoBtn)');
 if(keyboard)(control||$('inspect')).focus({preventScroll:true});
}
function closeEditor(){
 if(compact.matches)document.body.classList.add('editor-closed');
 focusCard();
}
$('closeInspector').onclick=closeEditor;
editor.addEventListener('keydown',e=>{
 if(e.key==='Escape'){e.preventDefault();closeEditor()}
});
for(const id of ['review','splitView','threshold']){
 $(id).addEventListener('keydown',e=>{
  if(e.key==='Escape'){e.preventDefault();tabs('workflow')}
 });
}
window.addEventListener('beforeunload',e=>{
 if(analysisDirty||nodes.some(n=>n.draft)){e.preventDefault();e.returnValue=true}
});

function openPicker(){
 const box=$('picker'),search=$('pickerSearch'),list=$('pickerList');
 function filter(){
  list.replaceChildren();
  for(const [type,meta] of Object.entries(TYPES)){
   if(!meta.name.toLowerCase().includes(search.value.trim().toLowerCase()))continue;
   const button=document.createElement('button');
   button.className='lib-node';
   button.textContent=meta.name;
   if(nodes.some(n=>n.type===type)){
    const hint=document.createElement('small');
    hint.textContent='Edit';
    button.append(hint);
   }
   button.onclick=e=>{
    box.close();
    insert(type,defaultIndex(type));
    visitInspector(e.detail===0);
   };
   list.append(button);
  }
  if(!list.children.length)list.textContent='No matching nodes.';
 }
 search.value='';search.oninput=filter;filter();
 box.showModal();search.focus();
}
$('closePicker').onclick=()=>$('picker').close();
$('addNode').onclick=openPicker;

const chromeSize=new ResizeObserver(()=>{
 const top=['.topbar','.context','#notice'].reduce((sum,s)=>sum+document.querySelector(s).offsetHeight,0);
 document.documentElement.style.setProperty('--chrome-height',top+'px');
});
for(const selector of ['.topbar','.context','#notice'])chromeSize.observe(document.querySelector(selector));
