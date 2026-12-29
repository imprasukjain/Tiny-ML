const fs=require('node:fs'),html=fs.readFileSync('index.html','utf8');
const {digit,alphaPowers,betaPowers}=new Function(html.slice(html.indexOf('const makePowers='),html.indexOf('const reportData='))+';return {digit,alphaPowers,betaPowers}')();
const tests=[];
for(const [ds,total] of [['MNIST',9990],['USPS',2007],['UCI',1797]]){
 for(const [name,powers] of [['Model Alpha',alphaPowers],['Model Beta',betaPowers]])
   tests.push([ds,name,784,x=>digit(x,powers).prediction,total]);
}
for(const [dataset,model,n,fn,total] of tests){
 const base='.cache/stress-'+dataset;
 const rows=fs.readFileSync(base+'.raw'),p=fs.readFileSync(base+'-'+model+'.pred');
 if(rows.length!==n*p.length || p.length!==total)throw Error(model+' size mismatch');
 let diff=0;
 for(let i=0;i<p.length;i++)diff+=Number(fn(rows.subarray(i*n,i*n+n))!==p[i]);
 console.log(dataset,model,p.length,'tests',diff,'mismatches');
 if(diff)process.exitCode=1;
}
