function openStability(){
 const handle=predictionHandle, workflow=cfg(), modal=document.createElement('dialog');
 if(!handle)return;
 modal.className='stability';modal.setAttribute('aria-labelledby','stitle');
 modal.innerHTML=`<div class="labhead"><h2 id="stitle">Feature stability</h2><button class="btn">Close</button></div>
 <p>Compare a separate recent cohort with the frozen ${esc(result.model)} model. Include <b>${esc(target)}</b> to check predictive contribution.</p>
 <label class="btn primary">Choose recent CSV<input type="file" accept=".csv" id="recent"></label> <small>2 MiB · 5,000 rows · No retraining</small>
 <div id="findings" role="status"></div>`;
 document.body.append(modal);modal.showModal();modal.querySelector('#stitle').append(infoButton('stability','Feature stability'));
 modal.querySelector('button.btn').onclick=()=>modal.close();modal.onclose=()=>modal.remove();
 const input=$('recent'),box=$('findings');
 input.onchange=async()=>{
  const f=input.files[0];if(!f)return;
  input.disabled=true;box.textContent='Comparing…';
  try{
   if(f.size>2097152)throw Error('Choose a CSV up to 2 MiB.');
   const recent=new TextDecoder('utf-8',{fatal:true}).decode(await f.arrayBuffer());
   const d=await(await post('/api/predict',{handle,workflow,recent})).json();
   if(handle!==predictionHandle)throw Error('Workflow changed. Run again.');
   const num=x=>x==null?'—':format(x);
   box.innerHTML=`<p>${d.training} training · ${d.holdout} holdout · ${d.recent} of ${d.uploaded} recent rows after cleaning</p>
    ${[d.reason,...d.warnings].filter(Boolean).map(msg=>'<p class="warning">'+esc(msg)+'</p>').join('')}
    ${d.policy?'<p>Positive '+esc(d.policy.positive)+' ≥ '+d.policy.threshold+'</p>':''}
    ${d.metrics.length?table(['Performance','Holdout','Recent'],d.metrics):''}
    <h3>Distribution · Training → recent</h3>
    ${table(['Input','Observed','Shift','New levels','Missing Δ','Next step','Signals'],d.features.map(v=>[v.name,v.train_n==null?'—':v.train_n+' → '+v.recent_n,v.distance==null?'—':v.measure+' '+num(v.distance),v.unseen==null?'—':pct(v.unseen),v.delta==null?'—':num(v.delta*100)+' pp',v.action,v.flags.join(', ')||'—']))}
    <p>Review at KS (numeric) or total variation (categories) ≥ 0.20, unseen ≥ 5%, or missing change ≥ 10 points. Need 30 observed per side. No drift flag does not establish predictive relevance.</p>
    ${d.features[0]?.current!=null?'<h3>Permutation contribution · '+(result.task==='classification'?'accuracy loss':'MAE increase')+'</h3>'+table(['Input','Holdout','Recent','Recent shuffle SD'],d.features.map(v=>[v.name,v.previous,v.current,v.spread]))+'<p>Three shuffles. Negative means improvement. Shuffle spread excludes sampling uncertainty. Correlated inputs can mask contribution.</p>':''}
    <small>Distribution shifts alone cannot establish relevance. Review flags are heuristics. Never drop automatically or tune on holdout.</small>`
  }catch(e){box.textContent=e.message}finally{input.disabled=false;input.value=''}
 }
}
