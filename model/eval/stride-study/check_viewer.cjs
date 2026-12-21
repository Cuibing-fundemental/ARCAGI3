"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const root=process.argv[2];
const result=JSON.parse(fs.readFileSync(path.join(root,"results.json"),"utf8"));
const {stages,groups}=result;
const dest=path.join(root,"tmp");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true,args:["--mute-audio","--disable-gpu"]});
 try{
  const p=await browser.newPage({viewport:{width:1350,height:1180}});
  const errors=[],external=[];
  p.on("pageerror",e=>{errors.push(e.message);console.error("Browser error",e.message)});
  p.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
  p.on("request",request=>{if(!request.url().startsWith("file:"))external.push(request.url())});
  const url=pathToFileURL(path.resolve("stride-check.html")).href;
  p.setDefaultTimeout(10000);
  const click=selector=>p.locator(selector).click();
  const select=(id,v)=>p.selectOption("#"+id,String(v));
  const ready=()=>p.waitForFunction(()=>document.getElementById('details').getAttribute('aria-busy')==="false"&&document.querySelectorAll("canvas").length===2);
  const choose=async (id,v)=>{await select(id,v);await ready()};
  const save=async name=>p.screenshot({path:path.join(dest,name+".png")});
  const number=async (id,v)=>{await p.locator("#"+id).fill(String(v));await p.locator("#"+id).press("Enter")};
  const scroll=async id=>p.evaluate(id=>document.getElementById(id).scrollIntoView({behavior:"instant"}),id);
  await p.goto(url,{timeout:60000});
  await ready();
  assert.equal(await p.locator("#window").inputValue(),"1");
  assert.equal(await p.locator("#a").inputValue(),"tuned");
  assert.equal(await p.locator("#b").inputValue(),"rl");
  await save("overview");
  for(const src of ["all","official","custom","all"]){
   await click('[data-source="'+src+'"]');await ready();
   for(const tag of stages){
    const value=await p.locator('tr[data-stage="'+tag+'"] b').textContent();
    assert.equal(value,groups[src][tag].mean.toFixed(2));
   }
   assert.equal(await p.locator("#level option").count(),groups[src].rl.n);
   assert.equal(await p.locator("#seedMean").isVisible(),stages.includes("seedc"));
  }
  const checks=await p.evaluate(async()=>{
   let count=0,frames=0,total=0,decisions=0;
   for(const r of data.levels){
    const doc=await unpack(r.key);
    if(doc.frames.length!==r.m||doc.actions.length!==r.m-1)throw Error("History length");
    frames+=doc.images;
    for(const s of stages){
     if(Object.keys(doc.series[s]).length!==r.models[s].trace.length)throw Error("Extra trials");
     for(const [k,phase,flag] of r.models[s].trace){
      const [status,seq]=doc.series[s][k];
      if((status==="advance")!==Boolean(flag))throw Error("Unexpected status");
      for(const [a,rule,image] of seq)if(a<=0||a>=8192||rule>=doc.rules.length||image<0||image>=doc.images)throw Error("Event mismatch");
      decisions+=seq.length;total++;
     }
    }
    count++;
   }
   return {count,frames,total,decisions};
  });
  assert.equal(checks.count,177);
  assert.equal(checks.total,stages.reduce((n,s)=>n+groups.all[s].queries,0));
  assert.equal(checks.decisions,stages.reduce((n,s)=>n+groups.all[s].steps,0));
  for(const s of stages){
   await choose("b",s);
   for(const k of [1,3,5,7,10]){
    const expected=await p.evaluate(([s,k])=>data.levels.filter(r=>r.models[s].k>=k).length,[s,k]);
    assert.equal(Number(await p.locator('tr:has([data-rank="'+k+'"]) .bText b').textContent()),expected);
   }
  }
  await choose("b","rl");await choose("a","tuned");
  await click('[data-rank="3"]');
  assert.equal(await p.locator("#byContent button").count(),result.comparisons.all["rl-tuned"].by_window[3].shared+result.comparisons.all["rl-tuned"].by_window[3].gains.length+result.comparisons.all["rl-tuned"].by_window[3].losses.length);
  await click("#byTitle");
  await click("#openTitle");await click('#openContent [data-key="cn04-c-01"]');await ready();
  assert.equal(await p.locator("#level").inputValue(),"cn04-c-01");
  assert.equal(await p.locator("#step").inputValue(),"0");
  assert.equal(await p.locator("#window").inputValue(),"3");
  await click("#openTitle");
  await click('#shortcuts button[data-key="re86-official-l08"]');await ready();
  assert.equal(await p.locator("#window").inputValue(),"6");
  assert.equal(await p.locator("#step").inputValue(),"214");
  assert.deepEqual(await p.locator("#gridRows .bText [data-trial]").evaluateAll(ns=>ns.map(b=>Number(b.dataset.trial))),[1,6,11,7,8]);
  await scroll("review");await save("comparison");
  await click('#gridRows .bText [data-trial="11"]');
  assert.equal(await p.locator("#window").inputValue(),"11");
  await click('[data-k="5"]');
  assert.equal(await p.locator("#status1").evaluate(n=>n.classList.contains("assumed")),true);
  await click('[data-k="6"]');await click("#next");
  assert.equal(await p.locator("#step").inputValue(),"215");
  await click("#start");assert.equal(await p.locator("#step").inputValue(),"0");
  await click("#cut");await click("#play");await p.waitForTimeout(850);
  if(await p.evaluate(()=>timer!==null))await click("#play");
  assert(Number(await p.locator("#step").inputValue())>=215);
  await p.evaluate(()=>{location.hash="#cn04-c-01/3/tuned/rl"});
  await p.waitForFunction(()=>document.getElementById("level").value==="cn04-c-01");await ready();
  await click("#next");const hash=await p.evaluate(()=>location.hash);
  await p.goto(url+hash);await p.reload();await ready();
  assert.equal(await p.locator("#step").inputValue(),"1");
  assert.equal(await p.locator("#window").inputValue(),"3");
  for(const f of ["gain","loss","diff","skip","success","full","back","all"]){
   await select("filter",f);
   const count=await p.locator("#level option").count();
   if(count)await ready();else assert(await p.locator("#empty").isVisible());
  }
  await p.setViewportSize({width:390,height:920});
  await p.evaluate(()=>scrollTo({top:0,behavior:"instant"}));await save("mobile");
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await scroll("review");await save("mobile-board");
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
  console.log("Offline adaptive browser checks passed",stages,checks);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
