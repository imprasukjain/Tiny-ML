// NumPy's integer powers wrap in signed 64-bit arithmetic.
const makePowers=seed=>Array.from({length:10},(_,i)=>Float64Array.from(seed,ch=>
 Number(BigInt.asIntN(64,BigInt(ch.charCodeAt(0))**BigInt(11+i)))/2**63));
const alphaPowers=makePowers(@ALPHA@);
const betaPowers=makePowers(@BETA@);
function wave(n,f,size,real){
 const a=2*Math.PI*n*f/size, m=real&&n!==0&&n!==27?2:1;
 return [m*Math.cos(a),m*Math.sin(a)];
}
const basis=(size,bins,n,real=false)=>Array.from({length:bins},(_,f)=>
 Array.from({length:n},(_,k)=>wave(k,f,size,real)));
const by=basis(28,3,28),bx=basis(54,4,28,true),ba=basis(3,3,3);
function grad(x,i,stride){
 const pos=stride===28?Math.floor(i/28):i%28;
 return pos===0?x[i+stride]-x[i]:pos===27?x[i]-x[i-stride]:(x[i+stride]-x[i-stride])/2;
}
function digit(x,powers){
 // d(d(X)) has shape [3,2,28,28]. Evaluate only the 57 required
 // inverse Fourier coefficients. The real transform has width 54.
 const g=[new Float64Array(784),new Float64Array(784)];
 for(let i=0;i<784;i++){g[0][i]=grad(x,i,28);g[1][i]=grad(x,i,1)}
 const z=new Float64Array(57),field=new Float64Array(784);
 for(let a=0;a<3;a++)for(let b=0;b<2;b++){
   for(let i=0;i<784;i++)field[i]=x[i]*(a===0?g[1][i]-g[0][i]:grad(g[b],i,a===1?28:1));
   for(let y=0;y<3;y++){
     const R=new Float64Array(28),I=new Float64Array(28);
     for(let r=0;r<28;r++){
       const [re,im]=by[y][r];
       for(let c=0;c<28;c++){
         const v=field[28*r+c];
         R[c]+=v*re; I[c]+=v*im;
       }
     }
     for(let u=0;u<(y===0?4:3);u++){
       let re=0,im=0;
       for(let c=0;c<28;c++){
         const [cr,ci]=bx[u][c];
         re+=R[c]*cr-I[c]*ci;im+=R[c]*ci+I[c]*cr;
       }
       for(let j=0;j<2;j++)for(let k=0;k<3;k++){
         const t=18*u+6*y+3*j+k;
         if(t<57)z[t]+=(j*b?-1:1)*(re*ba[k][a][0]-im*ba[k][a][1]);
       }
     }
   }
 }
 // The shared positive normalization factor does not affect argmin.
 const scores=powers.map(row=>row.reduce((s,v,i)=>s+v*z[i],0));
 const rank=Array.from(scores.keys()).sort((a,b)=>scores[a]-scores[b]);
 return {prediction:rank[0],rank,scores};
}
