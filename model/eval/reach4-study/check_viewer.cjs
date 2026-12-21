"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const root=process.argv[2],sub=process.argv[3]||".";
const result=JSON.parse(fs.readFileSync(path.join(root,sub,"results.json"),"utf8"));
const {stages,groups,windows}=result;
const dest=path.join(root,"..","artifacts","reach4-study",sub);
fs.mkdirSync(dest,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true,args:["--mute-audio","--disable-gpu"]});
 try{
  const p=await browser.newPage({viewport:{width:1350,height:1210}});
  const errors=[],external=[];
  p.on("pageerror",e=>errors.push(e.message));
  p.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
  p.on("request",request=>{if(!request.url().startsWith("file:"))external.push(request.url())});
  const url=pathToFileURL(path.resolve("reach4-check.html")).href;
  p.setDefaultTimeout(22000);
  const click=selector=>p.locator(selector).click();
  const select=(id,v)=>p.selectOption("#"+id,String(v));
  const ready=()=>p.waitForFunction(()=>document.getElementById('details').getAttribute('aria-busy')==="false"&&document.querySelectorAll("canvas").length===2);
  const choose=async (id,v)=>{await select(id,v);await ready()};
  const save=async name=>p.screenshot({path:path.join(dest,name+".png")});
  const number=async (id,v)=>{await p.locator("#"+id).fill(String(v));await p.locator("#"+id).press("Enter")};
  await p.goto(url,{timeout:90000});
  await ready();
  assert.equal(await p.locator("#window").inputValue(),"1");
  if(stages.length>1)assert.notEqual(await p.locator("#a").inputValue(),await p.locator("#b").inputValue());
  await save("overview");
  for(const src of ["all","official","custom","all"]){
   await click('[data-source="'+src+'"]');await ready();
   assert.deepEqual(await p.locator("#stats b").allTextContents(),stages.map(s=>groups[src][s].mean.toFixed(2)));
   assert.equal(await p.locator("#level option").count(),groups[src][stages[0]].n);
   assert.equal(await p.locator("#streamValues").isVisible(),stages.includes("seedc"));
   if(stages.includes("seedc")){
    const mean=["rl","seedb","seedc"].reduce((n,s)=>n+groups[src][s].mean,0)/3;
    assert((await p.locator("#streamValues").innerText()).includes(mean.toFixed(2)));
   }
  }
  for(const k of [1,2,3,5,10,11,50,225]){
   await number("kNum",k);
   for(const s of stages){
    await choose("b",s);
    const actual=await p.locator("#snap .bText b").allTextContents();
    const row=windows[k];
    assert.equal(actual[0],row[s+"_wins"]+" / "+row.n);
    assert.equal(parseFloat(actual[1]),Number(row[s+"_mean_through_k"].toFixed(2)));
   }
  }
  await number("kNum",10);
  const last=stages.includes("rl")?"rl":stages.at(-1),other=stages.includes("tuned")&&last!=="tuned"?"tuned":stages[0];
  await choose("a",other);await choose("b",last);
  await number("kNum",3);
  const stats=windows[3];
  const count=async label=>p.locator('#byContent button[data-group="'+label+'"]').count();
  assert.equal(await count("gain")+await count("both"),stats[last+"_wins"]);
  assert.equal(await count("loss")+await count("both"),stats[other+"_wins"]);
  if(last==="rl"&&other==="tuned"){
   assert.equal(await count("gain"),6);assert.equal(await count("loss"),3);
  }
  await click("#byTitle");
  const firstButton=p.locator("#byContent button").first();
  if(await firstButton.count()){
   const key=await firstButton.getAttribute("data-key");
   await firstButton.click();await ready();
   assert.equal(await p.locator("#level").inputValue(),key);
   assert.equal(await p.locator("#window").inputValue(),"3");
  }
  await click("#byTitle");
  const openCount=async s=>p.locator('#openContent button[data-group="'+s+'"]').count();
  assert.equal(await openCount("gain")+await openCount("both"),groups.all[last].full);
  assert.equal(await openCount("loss")+await openCount("both"),groups.all[other].full);
  if(last==="rl"&&other==="tuned"){
   await click("#openTitle");
   await click('#openContent button[data-group="gain"][data-key="cn04-c-01"]');await ready();
   assert.equal(await p.locator("#level").inputValue(),"cn04-c-01");
   assert.equal(await p.locator("#step").inputValue(),"0");
   assert.equal(await p.locator("#window").inputValue(),"3");
   await click('#openContent button[data-group="loss"][data-key="s5i5-c-02"]');await ready();
   assert.equal(await p.locator("#level").inputValue(),"s5i5-c-02");
   assert.equal(await p.locator("#step").inputValue(),"0");
   await click("#openTitle");
  }
  await number("kNum",10);
  const check=await p.evaluate(async()=>{
   let count=0,frames=0,total=0,decisions=0;
   for(const r of data.levels){
    const doc=await unpack(r.key);
    if(doc.frames.length!==r.m+1||doc.actions.length!==r.m)throw Error("Bad route");
    frames+=doc.images;
    for(const s of stages){
     let prev=0;
     for(let k=1;k<=r.m;k++){
      const [status,n,seq]=doc.series[s][k-1];
      if((status==="advance")!==r.models[s].won.includes(k))throw Error("Bad status");
      if((Array.isArray(seq)?seq.length:1+prev)!==n)throw Error("Bad sequence");
      if(Array.isArray(seq))for(const [move,rule,image] of seq){
       if(!(move>0&&move<8192&&image>=0&&image<doc.images&&rule<doc.rules.length))throw Error("Bad event");
      }
      prev=n;total++;decisions+=n;
     }
    }
    count++;
   }
   return {count,frames,total,decisions};
  });
  assert.equal(check.total,5863*stages.length);assert.equal(check.count,177);
  await choose("level","dc22-official-l06");
  await number("windowNum",4);
  assert.equal(await p.locator("#window").inputValue(),"4");
  assert.equal(await p.locator("#step").inputValue(),"213");
  await click("#start");assert.equal(await p.locator("#step").inputValue(),"0");
  await click("#cut");await click("#next");assert.equal(await p.locator("#step").inputValue(),"214");
  await click("#prev");
  await click("#play");await p.waitForTimeout(800);
  if((await p.locator("#play").innerText())==="暂停")await click("#play");
  assert(Number(await p.locator("#step").inputValue())>=214);
  await click("#cut");await p.locator("#review").scrollIntoViewIfNeeded();
  await p.evaluate(()=>document.getElementById("review").scrollIntoView({behavior:"instant"}));
  await save("comparison");
  await choose("level","ft09-c-01");
  await click('[data-k="2"]');await click("#next");
  const hash=await p.evaluate(()=>location.hash);
  await p.goto(url+hash,{timeout:80000});await p.reload({timeout:80000});await ready();
  assert.equal(await p.locator("#level").inputValue(),"ft09-c-01");
  assert.equal(await p.locator("#step").inputValue(),"1");
  assert.equal(await p.locator("#window").inputValue(),"2");
  if(last==="rl"&&other==="tuned"){
   await p.evaluate(()=>{location.hash="#wa30-official-l08/29/tuned/rl"});
   await p.waitForFunction(()=>document.getElementById("level").value==="wa30-official-l08");
   await ready();
   assert.equal(await p.locator("#step").inputValue(),"98");
   assert.equal(await p.locator("#window").inputValue(),"29");
  }
  for(const f of ["gain","loss","gap","diff","one","success","full","all"]){
   await select("filter",f);
   const count=await p.locator("#level option").count();
   if(count)await ready();
   else assert(await p.locator("#empty").isVisible());
  }
  await p.setViewportSize({width:390,height:920});
  await p.evaluate(()=>scrollTo({top:0,behavior:"instant"}));await save("mobile");
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await p.evaluate(()=>document.getElementById("review").scrollIntoView({behavior:"instant"}));
  await save("mobile-board");assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
  console.log("Offline browser checks passed",stages,check);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
