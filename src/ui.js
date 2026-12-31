const reportData=@REPORT@, examples=@EXAMPLES@;
const conditions=[...new Set(reportData.map(r=>r.condition))];
const common={
 accuracy:['Accuracy','Percentage of images classified correctly.',r=>+r.accuracy],
 balanced:['Balanced accuracy','Mean recall across classes, giving each class equal weight.',r=>+r.balanced],
 changed:['Prediction changes','How often a prediction changed from the unmodified image, including corrections.',r=>100*r.changed/r.total]
};
const metrics={
 ...common,
  recall3:['Digit 3 recall','Percentage of handwritten threes correctly recognized.',r=>100*r.correct_3/r.threes],
  as8:['3 mistaken for 8','Number of threes predicted as 8. Lower is better.',r=>+r.three_as_8,'count'],
  as5:['3 mistaken for 5','Number of threes predicted as 5. Lower is better.',r=>+r.three_as_5,'count'],
  false3:['False 3s','Number of other digits predicted as 3. Lower is better.',r=>+r.false_3,'count']
};
const mean=values=>values.reduce((a,b)=>a+b,0)/values.length;
const names=Object.keys(models);
const shared=[...new Set(reportData.map(r=>r.dataset))].filter(d=>names.every(m=>reportData.some(r=>r.dataset===d&&r.model===m)));
$('predictionCount').textContent=reportData.reduce((sum,r)=>sum+Number(r.total),0).toLocaleString('en-US');
function report(){
 const dataset=$('source').value;
 const rows=reportData.filter(r=>dataset==='All'?shared.includes(r.dataset):r.dataset===dataset);
 const tested=names.filter(m=>rows.some(r=>r.model===m));
 const [,definition,value,unit]=metrics[$('metric').value];
 const first=rows.filter(r=>r.model===tested[0]&&r.condition==='Original');
 const total=first.reduce((sum,r)=>sum+Number(r.total),0);
 const threes=first.reduce((sum,r)=>sum+Number(r.threes),0);
 const suffix=dataset==='All'?(unit?' · Counts summed across sources':' · Equal weight per source'):'';
 $('benchNote').textContent=total.toLocaleString('en-US')+' images per model'+' · '+threes.toLocaleString('en-US')+' threes'+suffix;
 $('definition').textContent=definition;
 $('reportHead').replaceChildren();
 for(const name of ['Input',...tested]){
   const th=document.createElement('th');
   th.scope='col';th.textContent=name.replace('Model ','');
   $('reportHead').append(th);
 }
 $('report').replaceChildren();
 const table=conditions.map(condition=>tested.map(model=>{
    const group=rows.filter(r=>r.model===model&&r.condition===condition).map(value);
    return unit?group.reduce((a,b)=>a+b,0):mean(group);
 }));
 const scale=unit?Math.max(1,...table.flat()):100;
 function addRow(label,values){
   const tr=$('report').insertRow();
   tr.insertCell().textContent=label;
   for(const v of values){
     const el=document.createElement('span');
     el.style.setProperty('--bar',100*v/scale+'%');
     el.textContent=unit?v.toLocaleString('en-US'):v.toFixed(2)+'%';
     tr.insertCell().append(el);
   }
   return tr;
 }
 addRow('Unmodified',table[0]);
 if(!unit)addRow('Stress mean',tested.map((_,i)=>mean(table.slice(1).map(row=>row[i])))).className='stressMean';
 for(let i=1;i<conditions.length;i++)addRow(conditions[i],table[i]);
}
$('metric').replaceChildren(...Object.entries(metrics).map(([key,[text]])=>new Option(text,key)));
$('metric').onchange=report;
$('source').onchange=report;
report();
const csvColumns=Object.keys(reportData[0]);
const csvText=[csvColumns.join(','),...reportData.map(r=>csvColumns.map(k=>r[k]).join(','))].join('\r\n')+'\r\n';
$('downloadResults').href=URL.createObjectURL(new Blob([csvText],{type:'text/csv;charset=utf-8'}));
function switchTab(){
 const name=location.hash==='#stress-tests'?'results':'digits';
 document.querySelectorAll('.panel').forEach(el=>el.hidden=el.id!==name);
 document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===name));
 window.scrollTo(0,0);
}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{
 location.hash={digits:'mnist',results:'stress-tests'}[b.dataset.view];switchTab();
});
window.addEventListener('hashchange',switchTab);switchTab();
function distort(x,n,key){
 const k=Number(key);
 if(!k)return x;
 const result=new Uint8ClampedArray(x.length);
 const get=(r,c)=>x[clamp(r,0,n-1)*n+clamp(c,0,n-1)];
 let state=42;
 function random(){state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+.5)/4294967296}
 const angle=(k===7?10:20)*Math.PI/180,cs=Math.cos(angle),sn=Math.sin(angle);
 const sigma=k===9?1:2;
 const taps=Array.from({length:8*sigma+1},(_,j)=>Math.exp(-.5*(j/sigma-4)**2));
 for(let i=0;i<x.length;i++){
   const r=Math.floor(i/n),c=i%n,m=(n-1)/2;
   let value=x[i];
   if(k===1)value=Math.floor(value*.55);
   if(k===2)value+=50;
   if(k>=3&&k<=5)value=get(r,c-(1<<(k-3)));
   if(k===6)value=get(r-2,c);
   if(k===7||k===8){
     const u=m+(c-m)*cs-(r-m)*sn,v=m+(c-m)*sn+(r-m)*cs;
     const a=Math.floor(u),b=Math.floor(v),du=u-a,dv=v-b;
     value=(1-dv)*(get(b,a)*(1-du)+get(b,a+1)*du)+dv*(get(b+1,a)*(1-du)+get(b+1,a+1)*du);
   }
   if(k===9||k===10){
     let sum=0,total=0;
     for(let a=0;a<taps.length;a++)for(let b=0;b<taps.length;b++){
       const t=taps[a]*taps[b];total+=t;sum+=t*get(r+a-4*sigma,c+b-4*sigma);
     }
     value=Math.floor(sum/total+1e-7);
   }
   if(k===11||k===12)value=Math.floor(value+(k===11?10:30)*Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random()));
   if(k===13&&Math.abs(r-m)<4&&Math.abs(c-m)<4)value=0;
   if(k===14)value=255-value;
   result[i]=value;
 }
 return result;
}
const ink=$('ink'),pen=ink.getContext('2d',{willReadFrequently:true});
const thumb=document.createElement('canvas');thumb.width=thumb.height=28;
const mini=thumb.getContext('2d',{willReadFrequently:true});
let sample=null,strokes=[],active=null,refresh=0;  // sample is [set, digit]
function normalized(){
 const a=pen.getImageData(0,0,420,420).data;
 let x0=420,y0=420,x1=0,y1=0,sx=0,sy=0,mass=0;
 for(let i=3,p=0;i<a.length;i+=4,p++){
   if(!a[i])continue;
   const x=p%420,y=Math.floor(p/420);
   x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x);y1=Math.max(y1,y);
   mass+=a[i];sx+=a[i]*x;sy+=a[i]*y;
 }
 if(!mass)return new Uint8Array(784);
 const scale=20/Math.max(1,x1-x0+1,y1-y0+1);
 mini.clearRect(0,0,28,28);mini.imageSmoothingEnabled=true;mini.imageSmoothingQuality='high';
 mini.drawImage(ink,14-(sx/mass+.5)*scale,14-(sy/mass+.5)*scale,420*scale,420*scale);
 const data=mini.getImageData(0,0,28,28).data;
 return Uint8Array.from({length:784},(_,i)=>data[4*i+3]);
}
function samplePixels(){return Uint8Array.from(atob(examples[sample[0]][sample[1]]),c=>c.charCodeAt(0))}
function classify(){
 refresh=0;
 const x=sample?samplePixels():normalized();
 const input=distort(x,28,$('digitEffect').value);
 const valid=x.some(v=>v),found=valid?readDigit(input):{};
 const before=valid&&$('digitEffect').value!=='0'?readDigit(x):null;
 paint('digitInput',input,a=>[a,a,a]);
 const seen=other==='Model Epsilon'?normalize(input):straighten(input),paper=Math.min(...seen);
 paint('uprightInput',seen.map(v=>v-paper),a=>[a,a,a]);
 for(const [id,name] of [['originalGuess','Original'],['otherGuess',other]]){
   $(id).textContent=valid?found[name]:'—';
   $(id).parentElement.classList.toggle('wrong',!!sample&&found[name]!==sample[1]);
 }
 $('comparison').textContent=!valid?'Draw a digit or pick a sample.':
   (sample?'The right answer is '+sample[1]+'. ':'')+
   (before?'Before the change: Original '+before.Original+', '+short(other)+' '+before[other]+'.':'');
 $('undo').disabled=!strokes.length;
 $('sourceLabel').textContent=sample?sample[0]+' sample · draw to replace':valid?'':'Draw here';
 press('sets',set);
 [...$('examples').children].forEach((el,i)=>el.setAttribute('aria-pressed',!!sample&&i===sample[1]));
}
// The screen compares the original with one other model at a time.
const short=name=>name.replace('Model ','');
const about={
 'Model Epsilon':['213 bytes',true,'Epsilon uses the same math as the original, but its string has 120 characters where the original has 57. That makes it 213 bytes of Python. It was fitted like Delta, plus digits written on a tablet by 30 people, 1s with a foot and quick, pointed 3s.',
   'Only Alpha and Beta have been run on USPS. Epsilon was picked from several equally good strings with these scores in view.'],
 'Model Delta':['189 bytes',true,'Delta uses the same math as the original, but its string has 96 characters where the original has 57. That makes it 189 bytes of Python. Its string was found by fitting real handwriting: 80,000 digits cut from documents, pen digits from ten people, and some MNIST.',
   'Only Alpha and Beta have been run on USPS. The original does better on MNIST.'],
 'Model Gamma':['154 bytes',true,'Gamma is the original program with a different 57-character string, so it is exactly the same size, 154 bytes of Python. Its string was found by fitting real handwriting: 80,000 digits cut from documents, pen digits from ten people, and some MNIST.',
   'Only Alpha and Beta have been run on USPS. The original does better on MNIST.'],
 'Model Alpha':['154 bytes',false,'Alpha is the original program with a different 57-character string, so it is exactly the same size, 154 bytes of Python. Its string was fitted on MNIST, tilted MNIST, pen digits from ten people and some UCI digits.',
   'The original has not been run on USPS. Alpha was fitted on 900 of the UCI digits. On the other 897 it scores 88.07%.'],
 'Model Beta':['154 bytes',false,'Beta is the original program with a different 57-character string, so it is exactly the same size, 154 bytes of Python. Its string was fitted on the MNIST, USPS and UCI training digits.',
   'The original has not been run on USPS.']
};
let other='Model Epsilon',set=Object.keys(examples)[0];
function press(id,value){
 [...$(id).children].forEach(b=>b.setAttribute('aria-pressed',b.dataset.value===value));
}
function score(model,dataset,clean){
 const rows=reportData.filter(r=>r.model===model&&r.dataset===dataset&&(r.condition==='Original')===clean);
 return rows.length?mean(rows.map(r=>100*r.correct/r.total)):null;
}
function fill(id,head,lines){
 const table=$(id);
 table.replaceChildren();
 const top=table.createTHead().insertRow(),body=table.createTBody();
 for(const [text,color] of [[head,''],['Original','original'],[short(other),short(other).toLowerCase()]]){
   const th=document.createElement('th');th.scope='col';th.textContent=text;th.className=color;top.append(th);
 }
 for(const [label,dataset,clean] of lines){
   const values=['Original',other].map(model=>score(model,dataset,clean));
   if(values.every(v=>v===null))continue;
   const tr=body.insertRow();tr.insertCell().textContent=label;
   for(const v of values){
     const td=tr.insertCell();
     td.textContent=v===null?'–':v.toFixed(2)+'%';
     if(!values.includes(null)&&v===Math.max(...values))td.className='best';
   }
 }
}
function compareWith(model){
 other=model;
 const [size,upright,text,note]=about[model],name=short(model);
 press('picker',model);
 $('otherCard').className=name.toLowerCase();
 $('otherName').textContent=name;$('otherSize').textContent=size;
 $('uprightFigure').hidden=!upright;
 $('inputLabel').textContent=upright?'What the original sees':'What both see';
 $('uprightLabel').textContent='What '+name+' sees';
 $('uprightText').textContent='Before reading, the page slides each row of the image sideways until the digit no longer leans, and centers it by weight. '+
   (name==='Epsilon'?'For Epsilon it also brings the digit to a similar height and width, and shifts the picture to an average of zero. Epsilon was made for this and does poorly without it. ':'The original does better without this step. ')+'It isn’t counted in the program’s size.';
 document.querySelectorAll('.upright').forEach(el=>el.hidden=!upright);
 $('aboutTitle').textContent='How does '+name+' work?';
 $('aboutModel').textContent=text;
 $('resultsTitle').textContent='Test results for the original and '+name;
 $('resultsNote').textContent=note;
 const sources=['Pen on paper','Tablet','MNIST','UCI','USPS'];
 fill('summary','Accuracy',[['Pen on paper','Pen on paper',true],['Drawn on a tablet','Tablet',true],['MNIST','MNIST',true]]);
 fill('cleanTable','Source',sources.map(d=>[d,d,true]));
 fill('changedTable','Source',sources.map(d=>[d,d,false]));
 classify();
}
function segment(id,values,label,act){
 $(id).replaceChildren(...values.map(value=>{
   const b=document.createElement('button');
   b.dataset.value=value;b.textContent=label(value);b.onclick=()=>act(value);
   return b;
 }));
}
function drawStroke(a,b){
 pen.strokeStyle='#5036c4';pen.lineWidth=33;pen.lineCap='round';pen.lineJoin='round';
 pen.beginPath();pen.moveTo(...a);pen.lineTo(b[0]+.001,b[1]+.001);pen.stroke();
}
function chooseDigit(n){
 sample=n;active=null;strokes=[];pen.clearRect(0,0,420,420);
 if(n){
   const pixels=samplePixels(),img=mini.createImageData(28,28);
   pixels.forEach((a,i)=>img.data.set([80,54,196,a],i*4));
   mini.putImageData(img,0,0);pen.imageSmoothingEnabled=true;pen.drawImage(thumb,0,0,420,420);
 }
 classify();
}
function point(e){
 const box=ink.getBoundingClientRect();
 return [(e.clientX-box.left)*420/box.width,(e.clientY-box.top)*420/box.height];
}
ink.onpointerdown=e=>{
 if(active!==null)return;
 if(sample)chooseDigit(null);
 active=e.pointerId;ink.setPointerCapture(active);
 const p=point(e);strokes.push([p]);drawStroke(p,p);
};
ink.onpointermove=e=>{
 if(active!==e.pointerId)return;
 const s=strokes[strokes.length-1],p=point(e);
 drawStroke(s[s.length-1],p);s.push(p);
 if(!refresh)refresh=requestAnimationFrame(classify);
};
ink.onpointerup=ink.onpointercancel=ink.onlostpointercapture=e=>{
 if(active===e.pointerId){active=null;classify()}
};
$('clear').onclick=()=>chooseDigit(null);
$('undo').onclick=()=>{
 active=null;strokes.pop();pen.clearRect(0,0,420,420);
 strokes.forEach(s=>s.forEach((p,i)=>drawStroke(s[Math.max(i-1,0)],p)));classify();
};
$('digitEffect').onchange=classify;
segment('picker',Object.keys(about),short,compareWith);
segment('sets',Object.keys(examples),name=>name,name=>{
 set=name;
 if(sample)chooseDigit([set,sample[1]]);else classify();
});
$('next').onclick=()=>chooseDigit([set,sample?(sample[1]+1)%10:0]);
for(let i=0;i<10;i++){
 const el=document.createElement('button');el.textContent=i;
 el.setAttribute('aria-label','Sample '+i);el.onclick=()=>chooseDigit([set,i]);$('examples').append(el);
}
chooseDigit([set,9]);
compareWith(other);
