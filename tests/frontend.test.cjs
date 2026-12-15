const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const root=path.resolve(__dirname,'..');
test('export produces parseable JSON with the exact supplied reviewer data',async()=>{
 let captured,clicked=false,filename;
 const element=()=>({textContent:'',hidden:false,addEventListener(){},classList:{toggle(){}},
  click(){clicked=true;filename=this.download;}});
 const context={window:{},document:{getElementById:element,querySelectorAll:()=>[],addEventListener(){},createElement:element},
  location:{protocol:'file:'},Blob,URL:{createObjectURL(b){captured=b;return 'blob:test'},revokeObjectURL(){}},setTimeout:fn=>fn()};
 vm.createContext(context);
 vm.runInContext(fs.readFileSync(path.join(root,'web/dist/app.js'),'utf8'),context);
 const report={reviewer_decisions:{a:{status:'confirmed',note:'test'}},release_status:'Human review required'};
 context.download(report,'report.json');
 assert.equal(clicked,true);assert.equal(filename,'report.json');
 assert.deepEqual(JSON.parse(await captured.text()),report);
});
test('standalone data bundle matches raw measured analysis and timeline bounds',()=>{
 const source=JSON.parse(fs.readFileSync(path.join(root,'web/dist/demo/analysis.json'),'utf8'));
 const context={window:{}};vm.createContext(context);
 vm.runInContext(fs.readFileSync(path.join(root,'web/dist/demo/data.js'),'utf8'),context);
 assert.equal(JSON.stringify(context.window.REDACTIQ_DEMO),JSON.stringify(source));
 assert.equal(source.frames.length,source.frame_count);
 for(const event of source.events){
  assert.ok(event.start>=0&&event.end<=source.duration_seconds);
  assert.equal(event.first_frame,event.frames[0]);
  assert.ok(source.frames[event.first_frame].temporal.some(a=>a.flagged));
 }
});
