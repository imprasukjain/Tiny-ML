const fs=require('node:fs'),html=fs.readFileSync('index.html','utf8');
const {readDigit,models}=new Function(html.slice(html.indexOf('const makePowers='),html.indexOf('const reportData='))+';return {readDigit,models}')();
for(const [dataset,total] of [['MNIST',9990],['USPS',2007],['UCI',1797],['Pen on paper',11317],['Tablet',3498]]){
 const base='.cache/stress-'+dataset;
 if(!fs.existsSync(base+'.raw')){console.log(dataset,'skipped, no saved input');continue}
 const rows=fs.readFileSync(base+'.raw');
 const saved=Object.fromEntries(Object.keys(models).map(name=>[name,fs.readFileSync(base+'-'+name+'.pred')]));
 const diff=Object.fromEntries(Object.keys(models).map(name=>[name,0]));
 if(rows.length!==784*total||Object.values(saved).some(p=>p.length!==total))throw Error(dataset+' size mismatch');
 for(let i=0;i<total;i++){
   const found=readDigit(rows.subarray(784*i,784*i+784));
   for(const name in found)diff[name]+=Number(found[name]!==saved[name][i]);
 }
 for(const name in diff){
   console.log(dataset,name,total,'tests',diff[name],'mismatches');
   if(diff[name])process.exitCode=1;
 }
}
