// Mirror parse_pipeline's ordering constraints. Equal stages may trade places.
// A workflow in progress may still need a model, target or supervised split.
const stage={
 dataset:0,eda:1,cleaner:2,drop_duplicates:3,select_features:3,
 impute:4,encode:5,scale:5,split:6,balance:7,model:8,evaluate:9
};
const stepName=type=>TYPES[type].name;
function defaultIndex(type){
 const next=nodes.findIndex(n=>stage[n.type]>stage[type]);
 return next<0?nodes.length:next;
}

function placement({type,id},gap){
 const old=id?nodes.findIndex(n=>n.id===id):-1;
 if(id&&old<0)return {error:'The workflow changed. Try again.'};
 if(!id&&nodes.some(n=>n.type===type))
  return {error:stepName(type)+' is already on the canvas. Select its card to edit it.'};
 if(gap<1||type==='dataset')return {error:'Dataset must stay first.'};
 if(gap>nodes.length)return {error:'Already last.'};
 const index=old>=0&&old<gap?gap-1:gap;
 if(old===index)return {error:'Already in this position.'};
 const others=nodes.filter(n=>n.id!==id);
 const before=others[index-1],after=others[index];
 if(type==='evaluate'&&!others.some(n=>n.type==='model'))return {error:'Add ML model before Evaluate.'};
 if(type==='balance'){
  const model=others.find(n=>n.type==='model');
  if(!others.some(n=>n.type==='split')||models[model?.params.algorithm]?.task!=='classification')
   return {error:'Balance classes needs a split and a classification model.'};
 }
 const limit=others.slice(0,index).find(n=>stage[n.type]>stage[type]);
 const prerequisite=others.slice(index).reverse().find(n=>stage[n.type]<stage[type]);
 if(limit)return {error:'Place '+stepName(type)+' before '+stepName(limit.type)+'.'};
 if(prerequisite)return {error:'Place '+stepName(type)+' after '+stepName(prerequisite.type)+'.'};
 return {index,old,description:stepName(type)+' · '+(after?'Before '+stepName(after.type):'After '+stepName(before.type))};
}

function commitPlacement(item,gap){
 const plan=placement(item,gap);
 if(plan.error){
  hint(plan.error,true);
  return false;
 }
 const step=plan.old<0?mk(item.type):nodes.splice(plan.old,1)[0];
 nodes.splice(plan.index,0,step);
 selected=step.id;
 changed();
 return true;
}

function insert(type,index){
 const existing=nodes.find(n=>n.type===type);
 if(!existing)return commitPlacement({type},index);
 selected=existing.id;
 render();
 status('Editing the existing step.');
 return true;
}

function move(id,index){
 const step=nodes.find(n=>n.id===id);
 if(step&&commitPlacement(step,index))focusCard();
}

function markLibrary(){
 for(const tile of $('library').querySelectorAll('[data-type]')){
  const used=nodes.some(n=>n.type===tile.dataset.type);
  tile.classList.toggle('in-use',used);
  const meta=TYPES[tile.dataset.type];
  tile.title=meta.name+' · '+meta.sub+(used?' · Already on canvas. Click to edit.':' · Drag to a gap or click to add.');
  tile.setAttribute('aria-label',meta.name+(used?', on canvas, edit':', add'));
 }
}

let hintTimer,scrollFrame;
function hint(message,error=false){
 const box=$('dropHint');
 clearTimeout(hintTimer);
 if(box.textContent!==message)box.textContent=message;
 box.classList.toggle('invalid',error);
 if(!drag&&message)hintTimer=setTimeout(()=>{box.textContent=''},3200);
}

function startDrag(e,item){
 const source=e.currentTarget;
 const ghost=document.createElement('div');
 ghost.className='stepGhost';
 ghost.textContent=stepName(item.type);
 document.body.append(ghost);
 drag={type:item.type,id:item.id,source,ghost};
 e.dataTransfer.effectAllowed=item.id?'move':'copy';
 e.dataTransfer.setData('application/x-studio-step',item.type);
 e.dataTransfer.setDragImage(ghost,16,16);
 source.classList.add('lifting');
 for(const gap of $('flow').querySelectorAll('.connector')){
  gap.classList.toggle('available',!placement(item,Number(gap.dataset.index)).error);
 }
 const first=placement(item,1);
 const possible=$('flow').querySelector('.available');
 hint(possible?stepName(item.type)+' · Drop on a blue gap':first.error,!possible);
}

function stopScroll(){
 cancelAnimationFrame(scrollFrame);
 scrollFrame=null;
}
function clearPosition(){
 $('flow').querySelectorAll('.dropover,.blocked').forEach(el=>el.classList.remove('dropover','blocked'));
}
function endDrag(){
 if(!drag)return;
 stopScroll();
 drag.source.classList.remove('lifting');
 drag.ghost.remove();
 $('flow').querySelectorAll('.available').forEach(el=>el.classList.remove('available'));
 clearPosition();
 drag=null;
 $('dropHint').removeAttribute('style');
 hint('');
}

function gapAt(target,x,y){
 const card=target.closest('.node');
 if(card){
  const rect=card.getBoundingClientRect();
  const after=innerWidth<=550?y>rect.top+rect.height/2:x>rect.left+rect.width/2;
  return Number(card.dataset.index)+Number(after);
 }
 const gap=target.closest('.connector,.drop-add');
 return gap?Number(gap.dataset.index):nodes.length;
}
function indicate(target,x,y){
 const gap=gapAt(target,x,y);
 const plan=placement(drag,gap);
 if(drag.gap!==gap){
  clearPosition();
  const point=gap?$('flow').querySelector('.connector[data-index="'+gap+'"]'):$('flow').firstElementChild;
  point.classList.add(plan.error?'blocked':'dropover');
  if(gap===nodes.length)$('flow').lastElementChild.classList.add(plan.error?'blocked':'dropover');
  drag.gap=gap;
 }
 hint(plan.error||plan.description,!!plan.error);
 const box=$('dropHint');
 const margin=box.offsetWidth/2+8;
 box.style.left=Math.max(margin,Math.min(x,innerWidth-margin))+'px';
 box.style.bottom=Math.max(8,innerHeight-y+32)+'px';
}

// Re-evaluate the gap under a stationary pointer while the canvas scrolls.
function autoScroll(){
 if(!drag)return;
 const {x,y}=drag, rect=canvasPane.getBoundingClientRect();
 const delta=y<rect.top+36?-6:y>rect.bottom-36?6:0;
 const top=canvasPane.scrollTop;
 canvasPane.scrollTop+=delta;
 if(top===canvasPane.scrollTop){scrollFrame=null;return}
 const target=document.elementFromPoint(x,y);
 if(target&&$('canvas').contains(target))indicate(target,x,y);
 scrollFrame=requestAnimationFrame(autoScroll);
}

$('canvas').addEventListener('dragover',e=>{
 if(!drag)return;
 e.preventDefault();
 indicate(e.target,e.clientX,e.clientY);
 // Receive the drop even on a rejected gap so the reason remains visible.
 e.dataTransfer.dropEffect=drag.id?'move':'copy';
 drag.x=e.clientX;drag.y=e.clientY;
 if(!scrollFrame)scrollFrame=requestAnimationFrame(autoScroll);
});
$('canvas').addEventListener('dragleave',e=>{
 if(!drag||$('canvas').contains(e.relatedTarget))return;
 stopScroll();clearPosition();drag.gap=null;
 $('dropHint').removeAttribute('style');
 hint('Drop on a blue gap or press Escape to cancel.');
});
$('canvas').addEventListener('drop',e=>{
 if(!drag)return;
 e.preventDefault();
 const item=drag,gap=gapAt(e.target,e.clientX,e.clientY);
 endDrag();
 if(commitPlacement(item,gap)){
  visitInspector(false);
  hint(stepName(item.type)+' · Step '+(nodes.findIndex(n=>n.id===selected)+1));
 }
});
document.addEventListener('dragend',endDrag,true);
