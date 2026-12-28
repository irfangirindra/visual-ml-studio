const ruleNames={missing_token:'Text token → missing',trim:'Trim spaces',lower:'Lowercase',upper:'Uppercase',text:'To text',number:'To number',date:'Parse date + calendar',present:'Keep non-missing',missing:'Keep missing',eq:'Keep =',ne:'Keep ≠',gt:'Keep >',ge:'Keep ≥',lt:'Keep <',le:'Keep ≤'};
function available(rules){
 const names=dataset.profile.fields.map(f=>f.name);
 for(const r of rules)if(r.op==='date')for(const part of ['year','month','weekday'])names.push(r.column+'_'+part);
 return [...new Set(names)].filter(c=>c!==target)
}
function inputFields(){
 return dataset?available(nodes.find(n=>n.type==='cleaner')?.params.rules||[]).filter(c=>c!==splitKey()).map(name=>({name})):[]
}
function openCleaner(node){
 const pane=$('ruleEditor');
 // Drafts live only on the UI node. cfg() serializes applied params only.
 const draft=structuredClone(node.draft??node.params.rules);
 const add=()=>draft.push({column:available(draft)[0]||'',op:'trim'});
 if(!node.draft&&!draft.length)add();
 pane.innerHTML=`<p id="draftState" role="status"></p>
 <div id="rules"></div>
 <div class="rulebar"><button class="btn" id="addRule">+ Add rule</button>
 <button class="btn" id="preview">Preview</button>
 <button class="btn primary" id="applyClean" disabled>Apply rules</button><button class="btn" id="cancelClean">Cancel</button></div>
 <div id="changes" role="status"></div>`;
 let revision=0, report=null;
 function invalidate(edit=true){
  if(edit)node.draft=draft;
  const count=node.params.rules.length;
  $('draftState').textContent=(node.draft?'Draft · ':'' )+count+' applied · Source unchanged';
  const label=$('flow').querySelector('.selected small');
  if(label)label.textContent=label.title=descriptor(node);
  revision++;report=null;$('applyClean').disabled=true;
  $('changes').textContent='Preview the draft before applying. Filters keep matching rows only.'
 }
 function selectRule(key,opts,value){
  return '<select aria-label="'+key+'" data-rule="'+key+'">'+Object.entries(opts).map(([k,label])=>'<option value="'+esc(k)+'" '+(k===value?'selected':'')+'>'+esc(label)+'</option>').join('')+'</select>'
 }
 function draw(edit=true){
  invalidate(edit);
  $('rules').innerHTML=draft.map((r,i)=>{
   const names=available(draft.slice(0,i)), eq=['eq','ne'].includes(r.op);
   const compare=eq||['gt','ge','lt','le'].includes(r.op);
   const columns=Object.fromEntries(names.map(k=>[k,k]));
   if(!names.includes(r.column))columns[r.column]='Unavailable · '+r.column;
   const detail=r.op==='date'?selectRule('format',{'%Y-%m-%d':'YYYY-MM-DD','%d/%m/%Y':'DD/MM/YYYY','%m/%d/%Y':'MM/DD/YYYY'},r.format):
    r.op==='missing_token'?'<input aria-label="Missing token" data-rule="value" maxlength="256" placeholder="Exact text" value="'+esc(r.value)+'">':
    compare?(eq?selectRule('kind',{number:'Number',text:'Text'},r.kind):'')+'<input aria-label="Comparison value" data-rule="value" maxlength="256" placeholder="'+(r.kind==='text'?'Exact text':'Number')+'" value="'+esc(r.value)+'">':'';
   return `<div class="rule" data-index="${i}"><b>${i+1}</b>${selectRule('column',columns,r.column)}${selectRule('op',ruleNames,r.op)}${detail}
    <button class="btn" title="Remove rule" aria-label="Remove rule ${i+1}">×</button></div>`
  }).join('');
  $('addRule').disabled=draft.length>=12;
  pane.querySelectorAll('.rule').forEach((row,i)=>{
   row.querySelector('button').onclick=()=>{draft.splice(i,1);draw();($('rules').querySelector('select')||$('addRule')).focus()};
   row.querySelectorAll('select,input').forEach(el=>{
    const key=el.dataset.rule;
    if(key==='value')el.oninput=()=>{draft[i].value=el.value;invalidate()};
    else el.onchange=()=>{
     if(key==='op')draft[i]={column:draft[i].column,op:el.value,format:'%Y-%m-%d',kind:'number',value:''};
     else draft[i][key]=el.value;
     draw();
     $('rules').children[i].querySelector('[data-rule="'+key+'"]').focus()
    }
   })
  })
 }
 $('addRule').onclick=()=>{add();draw();$('rules').lastElementChild.querySelector('select').focus()};
 $('cancelClean').onclick=()=>{
  delete node.draft;render();editor.scrollTop=0;focusCard();
 };
 $('preview').onclick=async()=>{
  invalidate(false);
  const token=revision, area=$('changes');
  area.textContent='Checking data…';
  try{
   const d=await(await post('/api/clean-preview',{dataset:dataset.id,target,rules:draft})).json();
   if(token!==revision||!area.isConnected)return;
   report=d;
   const dropped=d.before-d.after, invalid=d.steps.reduce((a,x)=>a+x.invalid,0);
   area.innerHTML='<h3>Preview</h3>'+metrics([['Rows before',d.before],['Rows after',d.after],['Dropped',dropped],['Missing cells',d.missing_before+' → '+d.missing_after]])+
    (d.after<12?'<p class="warning">Keep at least 12 rows for training.</p>':'')+
    (d.steps.some(x=>x.masked)?'<p>'+d.steps.reduce((n,x)=>n+x.masked,0)+' cells marked missing by your token rules.</p>':'')+
    (invalid?'<p class="warning">'+invalid+' conversion failures across steps. Final missing cells include derived columns and exclude filtered rows.</p>':'')+
    '<p>Examples show failures first. Row numbers refer to the original CSV records.</p>'+
    d.steps.map((x,i)=>`<section class="result-section"><h3>${i+1} &nbsp; ${esc(x.column)} · ${esc(ruleNames[x.op])}</h3>
    <p>${x.changed} affected · ${x.before-x.after} dropped · Missing ${x.missing_before} → ${x.missing_after} · ${esc(x.types.join(' → '))}</p>
    ${x.added.length?'<p>Original date becomes ISO text. Added year, month and weekday (Monday = 0). Use Select Features to exclude raw dates.</p>':''}
    ${table(['Row','Before','After',...x.added],x.examples.map(row=>row.map((v,i)=>i>0&&typeof v==='string'&&v.trim()!==v?JSON.stringify(v):v)))}</section>`).join('');
   $('applyClean').disabled=!d.after;
   const bar=pane.querySelector('.rulebar');
   const head=compact.matches?editor.querySelector('.side-head').offsetHeight:0;
   const offset=area.getBoundingClientRect().top-editor.getBoundingClientRect().top;
   if(area.getBoundingClientRect().bottom>editor.getBoundingClientRect().bottom){
    editor.scrollTop+=offset-head-bar.offsetHeight-6;
   }
  }catch(e){if(token===revision&&area.isConnected){
    area.textContent=e.message;area.scrollIntoView({block:'nearest'});
   }}
 };
 $('applyClean').onclick=()=>{
  if(!report||!pane.isConnected||!nodes.includes(node))return;
  if(busy)return alert('Wait for training to finish before applying changes.');
  const stale=nodes.find(n=>n.type==='select_features')?.params.columns.filter(c=>!report.columns.includes(c));
  if(stale?.length)return alert('Deselect these derived fields first: '+stale.join(', '));
  const lost=report.before-report.after, invalid=report.steps.reduce((sum,x)=>sum+x.invalid,0);
  if((lost||invalid)&&!confirm('Apply to this workflow? '+lost+' rows removed, '+invalid+' values converted to missing. Source unchanged.'))return;
  delete node.draft;
  node.params.rules=structuredClone(draft);changed();focusCard();editor.scrollTop=0;
 };
 draw(false)
}
