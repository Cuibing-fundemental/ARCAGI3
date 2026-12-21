"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const root=process.argv[2],sub=process.argv[3]||".";
const dst=path.join(root,"..","artifacts","size9-study");
const results=JSON.parse(fs.readFileSync(path.join(root,sub,"scale.json"),"utf8"));
const main=JSON.parse(fs.readFileSync(path.join(root,sub,"summary.json"),"utf8"));
const previous=JSON.parse(fs.readFileSync(path.join(root,"..","last-study/summary.json"),"utf8"));
const names=["4B_sft","4B_terminal","4B_bonus","9B_sft","9B_terminal","9B_bonus"];
fs.mkdirSync(dst,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true,args:["--mute-audio","--disable-gpu"]});
 try{
  const p=await browser.newPage({viewport:{width:1380,height:1370}});
  const log=[];p.on("pageerror",e=>log.push(e.message));
  p.on("console",m=>{if(m.type()==="error")log.push(m.text())});
  p.setDefaultTimeout(18000);
  await p.goto(pathToFileURL(path.resolve("size9-check.html")).href,{timeout:70000});
  const click=selector=>p.locator(selector).click();
  const select=(id,v)=>p.selectOption("#"+id,String(v));
  const stable=()=>p.waitForFunction(()=>document.images.length===2&&[...document.images].every(i=>i.complete&&i.naturalWidth===64));
  const ids=()=>p.locator("#level option").evaluateAll(y=>y.map(e=>e.value));
  const data=()=>p.locator("#totals strong").evaluateAll(y=>y.map(e=>e.textContent));
  const ready=async group=>{
   assert.deepEqual(await data(),names.map(label=>group.totals[label]+" / "+group.n));
   assert.equal((await ids()).length,group.n);
  };
  await stable();
  await p.screenshot({path:path.join(dst,"overview.png")});
  for(const [k,w] of Object.entries(results.windows)){
   await click('#quick button[data-k="'+k+'"]');
   await select("filter","all");
   await select("source","all");await ready(w.all);
   for(const v of ["official","custom","all"]){await select("source",v);await ready(w[v])}
   if(+k){
      await p.check("#strict");await ready(w.prefix);await p.uncheck("#strict");
   }else assert(await p.locator("#strict").isDisabled());
   for(const [mode,diff] of [
    ["45",main.windows[k]["bonus-terminal"]],["12",previous.windows[k]["bonus-terminal"]],
    ["02",previous.windows[k]["bonus-sft"]],["35",main.windows[k]["bonus-sft"]]]){
      await click('#modes button[data-mode="'+mode+'"]');
      for(const [filter,which] of [["new","new"],["lost","lost"]]){
        await select("filter",filter);const actual=await ids();
        assert.deepEqual(actual,diff[which]);
        assert.equal(await p.locator("#viewer").isVisible(),!!actual.length);
        if(actual.length){
          await click("#jump");
          assert((await p.evaluate(()=>pivot))>=0);
          assert.equal(await p.inputValue("#step"),String(await p.evaluate(()=>pivot)));
        }
      }
      await select("filter","all");
   }
   for(const [mode,arm] of [["03","sft"],["25","bonus"]]){
      await click('#modes button[data-mode="'+mode+'"]');
      for(const [filter,key] of [["new","gained"],["lost","lost"]]){
        await select("filter",filter);assert.deepEqual(await ids(),w.all.scale[arm][key].map(t=>t[0]));
      }
      await select("filter","all");
   }
   await select("level","ls20-c-04");await stable();
   const src=await p.locator("#cards img").evaluateAll(xs=>xs.map(x=>x.src));assert.equal(src[0],src[1]);
   assert((await p.textContent("#question")).startsWith("Infer one local rule"));
   await click("#questions summary");
   for(const a of [0,1,2,3,4,5]){
      await select("policy",a);const prompt=await p.textContent("#decision");
      assert(prompt.includes("Rule inferred from play history: "));
      assert(prompt.endsWith("Move:"));
   }
   await click("#questions summary");
   await click("#next");await stable();assert.equal(await p.inputValue("#step"),"1");
   await click("#prev");await click("#reset");
   const cap=await p.getAttribute("#step","max");
   await p.locator("#step").fill(cap);await stable();
   assert(await p.locator("#next").isDisabled());
   await click("#reset");
   if(k==="5"&&fs.existsSync(path.join(root,"paths.csv"))){
     await select("level","ar25-c-08");
     assert(await p.locator("#routes").isVisible());
     await click("#routes summary");
     assert.equal(await p.locator("#routeSteps b").count(),2);
     assert((await p.textContent("#routeChoices")).includes("/"));
     if(await p.locator("#routeSteps button").count()){
       const jump=p.locator("#routeSteps button").first();
       const expected=Number((await jump.textContent()).match(/[0-9]+/)[0])-1;
       await jump.click();assert.equal(Number(await p.inputValue("#step")),expected);
     }
     await click("#routes summary");
     await select("level","cn04-c-06");
     assert((await p.textContent("#routeChoices")).includes("（0 /"));
     await select("level","ls20-c-04");await stable();
   }
   if(k==="5"&&fs.existsSync(path.join(root,"paired-prompts.csv"))){
     assert(await p.locator("#cross").isVisible());
     await click("#cross summary");
     assert.equal(await p.locator("#crossCells td").count(),6);
     await click("#cross summary");
   }
  }
  if("0" in results.windows){
    await p.evaluate(()=>{location.hash="#0/lp85-c-04/1/2/diff"});
    await p.waitForFunction(()=>current.key==="lp85-c-04"&&document.getElementById("step").value==="7");
    await stable();
    assert.deepEqual(await p.locator(".next").evaluateAll(xs=>xs.map(x=>x.textContent.slice(-6))),["(13,6)","(29,6)"]);
  }
  await click('#modes button[data-mode="25"]');
  if(await p.locator("#cases button").count()){await p.locator("#cases button").first().click();await stable()}
  await p.screenshot({path:path.join(dst,"comparison.png")});
  await p.setViewportSize({width:390,height:844});await stable();
  await p.evaluate(()=>window.scrollTo(0,0));
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.screenshot({path:path.join(dst,"mobile.png")});
  assert.deepEqual(log,[]);
  console.log("Matched totals, outcome lists, playback, raw prompts, cases, links and mobile layout verified.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
