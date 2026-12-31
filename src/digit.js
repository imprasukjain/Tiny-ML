// NumPy's integer powers wrap in signed 64-bit arithmetic.
const makePowers=seed=>Array.from({length:10},(_,i)=>Float64Array.from(seed,ch=>
 Number(BigInt.asIntN(64,BigInt(ch.charCodeAt(0))**BigInt(11+i)))/2**63));
const models={
 'Original':makePowers(@ORIGINAL@),
 'Model Beta':makePowers(@BETA@),
 'Model Alpha':makePowers(@ALPHA@),
 'Model Gamma':makePowers(@GAMMA@),
 'Model Delta':makePowers(@DELTA@),
 'Model Epsilon':makePowers(@EPSILON@)
};
function wave(n,f,size,real){
 const a=2*Math.PI*n*f/size, m=real&&n!==0&&n!==27?2:1;
 return [m*Math.cos(a),m*Math.sin(a)];
}
const basis=(size,bins,n,real=false)=>Array.from({length:bins},(_,f)=>
 Array.from({length:n},(_,k)=>wave(k,f,size,real)));
const by=basis(28,4,28),bx=basis(54,5,28,true),ba=basis(3,3,3);
function grad(x,i,stride){
 const pos=stride===28?Math.floor(i/28):i%28;
 return pos===0?x[i+stride]-x[i]:pos===27?x[i]-x[i-stride]:(x[i+stride]-x[i-stride])/2;
}
// Read a picture through rows v = fy*r + y0 and columns u = fx*c + lean*fy*r + x0, blending neighboring pixels.
function resample(x,fx,fy,lean,y0,x0){
 const out=new Float64Array(784),get=(r,c)=>r<0||r>27||c<0||c>27?0:x[28*r+c];
 for(let i=0;i<784;i++){
   const r=Math.floor(i/28)-13.5,v=fy*r+y0,u=fx*(i%28-13.5)+lean*fy*r+x0;
   const b=Math.floor(v),a=Math.floor(u),dv=v-b,du=u-a;
   out[i]=(1-dv)*((1-du)*get(b,a)+du*get(b,a+1))+dv*((1-du)*get(b+1,a)+du*get(b+1,a+1));
 }
 return out;
}
function shape(x){
 let total=0,sr=0,sc=0,srr=0,src=0,scc=0;
 for(let i=0;i<784;i++){
   const r=Math.floor(i/28),c=i%28,v=x[i];
   total+=v;sr+=v*r;sc+=v*c;srr+=v*r*r;src+=v*r*c;scc+=v*c*c;
 }
 if(!total)return null;
 const y0=sr/total,x0=sc/total;
 return {y0,x0,tall:srr/total-y0*y0,wide:scc/total-x0*x0,both:src/total-y0*x0,total};
}
// Slide each row sideways until the ink leans neither way, then center it by weight.
// The same step as photo/straighten.py. Models Gamma and Delta use it.
function straighten(x){
 const s=shape(x);
 return s?resample(x,1,1,s.both/Math.max(s.tall,1e-6/s.total),s.y0,s.x0):new Float64Array(784);
}
// The same, and also bring the digit to a similar height and width, and shift the picture to an average of zero.
// The same step as photo/normalize.py. Model Epsilon uses it.
function normalize(x){
 const dark=x.reduce((a,v)=>Math.min(a,v),255); // a gray background isn't ink
 x=x.map(v=>v-dark);
 const s=shape(x);
 if(!s)return new Float64Array(784);
 const limit=(v,lo,hi)=>Math.min(hi,Math.max(lo,v)),lean=s.both/Math.max(s.tall,1e-6);
 const tall=Math.sqrt(Math.max(s.tall,0))/5.8,wide=Math.sqrt(Math.max(s.wide-lean*lean*s.tall,.05))/4.6;
 const out=resample(x,limit(wide**.75*tall**.25,.35,2.2),limit(tall,.5,1.8),lean,s.y0,s.x0);
 const mean=out.reduce((a,v)=>a+v,0)/784;
 return out.map(v=>v-mean);
}
function measure(x,rows){
 // d(d(X)) has shape [3,2,28,28]. Evaluate only the required inverse Fourier
 // coefficients, 57 from three rows or 120 from four. Model Delta uses the first 96. The real transform has width 54.
 const g=[new Float64Array(784),new Float64Array(784)];
 for(let i=0;i<784;i++){g[0][i]=grad(x,i,28);g[1][i]=grad(x,i,1)}
 const size=rows===3?57:120,z=new Float64Array(size),field=new Float64Array(784);
 for(let a=0;a<3;a++)for(let b=0;b<2;b++){
   for(let i=0;i<784;i++)field[i]=x[i]*(a===0?g[1][i]-g[0][i]:grad(g[b],i,a===1?28:1));
   for(let y=0;y<rows;y++){
     const R=new Float64Array(28),I=new Float64Array(28);
     for(let r=0;r<28;r++){
       const [re,im]=by[y][r];
       for(let c=0;c<28;c++){
         const v=field[28*r+c];
         R[c]+=v*re; I[c]+=v*im;
       }
     }
     for(let u=0;u<(rows===4?5:y===0?4:3);u++){
       let re=0,im=0;
       for(let c=0;c<28;c++){
         const [cr,ci]=bx[u][c];
         re+=R[c]*cr-I[c]*ci;im+=R[c]*ci+I[c]*cr;
       }
       for(let j=0;j<2;j++)for(let k=0;k<3;k++){
         const t=6*rows*u+6*y+3*j+k;
         if(t<size)z[t]+=(j*b?-1:1)*(re*ba[k][a][0]-im*ba[k][a][1]);
       }
     }
   }
 }
 return z;
}
// Every model's answer for one 28 x 28 image. The lowest score wins, so the
// shared positive normalization factor can be left out.
function readDigit(x){
 const upright=straighten(x),plain=measure(x,3);
 const inputs={'Model Gamma':measure(upright,3),'Model Delta':measure(upright,4),'Model Epsilon':measure(normalize(x),4)};
 return Object.fromEntries(Object.entries(models).map(([name,powers])=>{
   const z=inputs[name]||plain;
   const scores=powers.map(row=>row.reduce((s,v,i)=>s+v*z[i],0));
   return [name,scores.indexOf(Math.min(...scores))];
 }));
}
