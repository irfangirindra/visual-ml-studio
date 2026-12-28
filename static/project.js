// Only aggregate metrics and validated settings travel in the project.
let labPrefs=null,runLog=[],archived=0,manifest=null;
function resetProject(){
 runLog=[];archived=0;labPrefs=manifest=null;
 $('project').replaceChildren()
}
function rememberLab(){
 labPrefs={task:$('labtask').value,target:$('labtarget').value,metric:$('rankby').value,
  folds:Number($('folds').value),search:$('searchmode').value==='two',
  algorithms:[...document.querySelectorAll('#choices :checked')].map(b=>b.value)}
}
function logRows(rows){
 runLog=[...rows,...runLog].slice(0,20);
 archived=Math.min(archived,Math.max(0,runLog.length-rows.length));
 if(!$('project').classList.contains('hidden'))showProject()
}
function recordRun(r,seconds){
 const metric=r.task==='classification'?'Accuracy':r.task==='regression'?'RMSE':r.metrics.Silhouette!=null?'Silhouette':'Clusters';
 logRows([{at:new Date().toISOString(),weight:r.balance?.method||'none',scope:r.split?'Holdout':'In sample',algorithm:nodes.find(n=>n.type==='model').params.algorithm,
  strategy:r.split?.strategy||'none',metric,score:r.metrics[metric],sd:null,seconds,folds:0,
  rows:r.test_rows??r.rows,target:target||null,cutoff:r.decision?.threshold??null}])
}
function recordComparison(d){
 const at=new Date().toISOString();
 logRows(d.candidates.map(c=>({at,scope:'CV',weight:d.balance||'none',params:c.params,algorithm:c.algorithm,strategy:d.split.strategy,metric:d.metrics[0],score:c.mean[0],sd:c.std[0],
  seconds:c.fit_seconds,folds:d.folds,rows:d.validation.reduce((n,x)=>n+x.test,0),target:d.target,cutoff:null})))
}
function clearLive(){
 result=null;predictionHandle=null;
 $('result-tag').textContent='—';
 $('result').innerHTML='<div class="empty"><h2>Run the restored workflow</h2><p>Previous scores are in Project. Predictions require a new fit.</p></div>';
 for(const name of ['lab','threshold','review','splitView','predict'])$(name).replaceChildren();
 snapshot='';experiment=null;drag=null
}
function showProject(){
 const pane=$('project');
 if(!dataset||busy){pane.textContent='Finish loading or running, then reopen Project.';return}
 const id=dataset.id;
 pane.innerHTML=`<div class="labhead"><div><h2>Project</h2><small>Portable settings · Visual ML Studio 0.13.9</small></div>
 <button class="btn primary" id="saveProject">Save project</button></div>
 <div class="labbox projectCard">
 <h3>${esc(dataset.name)}</h3>
 <p>${dataset.profile.rows.toLocaleString()} rows · ${dataset.profile.columns} columns · ${nodes.length} nodes · Target ${esc(target||'—')}</p>
 <small>Includes applied settings, filter values, labels and history. Excludes CSV rows, predictions and fitted models.</small>
 <hr><div class="labhead"><div><h3>Open project</h3><small>Load the original CSV or sample first. Restore verifies the current dataset.</small></div>
 <button class="btn" id="openProject">Choose file</button><input id="projectFile" hidden type="file" accept=".vml,.json"></div>
 <div id="pending"></div></div>
 <p id="projectStatus" role="status"></p>
 <div class="labhead"><div><h2>Run history</h2><small>Last 20 entries · CV uses training folds only</small></div>
 <button class="btn" id="clearLog" ${runLog.length?'':'disabled'}>Clear history</button></div>
 <div id="records"></div>
 <p>CV time is total fit time. Holdout and clustering time includes evaluation. Compare only like tasks and splits.</p>`;
 const note=$('projectStatus');
 if(manifest)note.textContent='Restored · '+new Date(manifest.saved).toLocaleString()+' · Matched '+manifest.data.fingerprint.slice(0,12)+(result?'':' · Run again for live results.');
 $('records').innerHTML=runLog.length?`<div class="table-wrap"><table><thead><tr><th>Model / target</th><th>Scope</th><th>Split</th><th>Metric</th><th>Score</th><th>Time</th><th>Run</th></tr></thead><tbody>${runLog.map((h,i)=>`<tr>
 <td>${esc(models[h.algorithm].label)}${h.weight==="balanced"?" · Balanced":""}<small>${esc(h.target||'—')}${h.cutoff==null?'':' · ≥ '+h.cutoff}</small><small>${esc(Object.entries(h.params||{}).map(([k,v])=>k+'='+v).join(' · '))}</small></td>
 <td><span class="scope">${h.folds?h.folds+'-fold ':''}${esc(h.scope)}</span><small>${h.rows} rows</small></td>
 <td>${h.strategy==='none'?'—':modeName(h.strategy)}</td><td>${esc(h.metric)}</td>
 <td><strong>${format(h.score)}</strong>${h.sd==null?'':'<small>± '+format(h.sd)+'</small>'}</td>
 <td>${Math.round(h.seconds*1000)} ms</td><td>${esc(new Date(h.at).toLocaleTimeString())}<small>${i>=runLog.length-archived?'Archived':'Session'} · ${esc(new Date(h.at).toLocaleDateString())}</small></td>
 </tr>`).join('')}</tbody></table></div>`:'<p>No runs yet. Compare models or run the pipeline.</p>';
 $('clearLog').onclick=()=>{if(confirm('Clear this session’s history? Saved files will not change.')){runLog=[];archived=0;showProject()}};
 $('saveProject').onclick=async()=>{
  try{
   const resp=await post('/api/project/save',{...cfg(),history:runLog,lab:labPrefs});
   const file=await resp.blob();
   if(!note.isConnected)return;
   const a=document.createElement('a');a.href=URL.createObjectURL(file);
   a.download='Studio-'+new Date().toISOString().replace(/[:.]/g,'-')+'.vml';
   a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
   note.textContent='Download requested. Keep the original data separately.'
  }catch(e){note.textContent=e.message}
 };
 $('openProject').onclick=()=>{$('projectFile').value='';$('projectFile').click()};
 $('projectFile').onchange=()=>{
  const file=$('projectFile').files[0],slot=$('pending');
  slot.replaceChildren();note.textContent='';
  if(!file)return;
  if(file.size>524288){note.textContent='File exceeds 512 KiB.';return}
  slot.innerHTML='<span></span><button class="btn primary">Verify &amp; restore</button>';
  slot.firstChild.textContent=file.name;
  slot.lastChild.onclick=async()=>{
   try{
    const original=JSON.stringify(cfg());
    const doc=await(await req('/api/project/open/'+id,{method:'POST',body:file})).json();
    if(!note.isConnected||busy||original!==JSON.stringify(cfg())||file!==$('projectFile').files[0])return;
    if(!confirm('Dataset verified. Replace current workflow and history? Unapplied drafts, unsaved changes and live predictions will be cleared.'))return;
    const restored=doc.nodes.map(n=>({id:newNodeId(),type:n.type,params:n.params}));
    resetWorkspace();clearLive();nodes=restored;target=doc.target||'';selected=nodes.find(n=>n.type==='model').id;
    labPrefs=doc.lab;runLog=doc.history;archived=runLog.length;manifest={saved:doc.saved,data:doc.data};
    tabs('workflow');changed(true);status('Project restored · Run pipeline to fit');tabs('project')
   }catch(e){note.textContent=e.message}
  }
 }
}
