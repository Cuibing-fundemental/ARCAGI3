"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"), path=require("node:path"), assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const dir=process.argv[2], dst=path.join(dir,"..","artifacts","last-study");
const summary=JSON.parse(fs.readFileSync(path.join(dir,process.argv[3]||".","summary.json"),"utf8"));
fs.mkdirSync(dst,{recursive:true});
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true,args:["--disable-gpu","--mute-audio"]});
  try{
    const p=await browser.newPage({viewport:{width:1360,height:1340}});
    const errors=[];
    p.on("pageerror",err=>errors.push(err.message));
    p.on("console",msg=>{if(msg.type()==="error")errors.push(msg.text())});
    p.setDefaultTimeout(12000);
    await p.goto(pathToFileURL(path.resolve("last-handoff-check.html")).href);
    const ok=()=>p.waitForFunction(()=>document.images.length===3&&[...document.images].every(x=>x.complete&&x.naturalWidth===64));
    const select=(id,v)=>p.selectOption("#"+id,String(v));
    const click=id=>p.click("#"+id);
    const rewind=async()=>{await click("reset");await ok()};
    const heading=()=>p.locator("#summary strong").evaluateAll(x=>x.map(e=>e.textContent));
    await ok();
    await p.screenshot({path:path.join(dst,"viewer-main.png")});
    await click("lp");await ok();
    assert.equal(await p.inputValue("#level"),"lp85-c-04");
    assert.equal(await p.inputValue("#step"),"4");
    assert.equal(new Set(await p.locator(".quote").allTextContents()).size,1);
    assert.deepEqual(await p.locator(".next").evaluateAll(xs=>xs.map(x=>x.textContent.slice(-6))),["(13,6)","(13,6)","(29,6)"]);
    await click("vc");await ok();
    assert.equal(await p.inputValue("#level"),"vc33-official-l05");
    for(const k of [5,6,7,8,9,10,3,0].filter(n=>n in summary.windows)){
      await p.click('#quick button[data-k="'+k+'"]');
      await click("case");await ok();
      assert.equal(await p.inputValue("#level"),"ls20-c-04");
      assert.equal(await p.getAttribute("#step","max"),String(await p.evaluate(()=>Math.max(...current.series.map(s=>s.moves.length)))));
      assert((await p.textContent("#question")).startsWith("Infer one local rule"));
      await p.locator("#questions summary").click();
      for(const n of [0,1,2]){
        await select("policy",n);
        const raw=await p.locator(".quote").nth(n).textContent();
        const decision=await p.textContent("#decision");
        assert(decision.includes("Rule inferred from play history: "+raw));
        assert(decision.endsWith("Move:"));
      }
      await p.locator("#questions summary").click();
      const initial=await p.locator("img").evaluateAll(x=>x.map(e=>e.src));
      assert.equal(new Set(initial).size,1);
      for(const src of ["official","custom","all"]){
        await select("source",src);
        const ch=summary.windows[k][src];
        assert.deepEqual(await heading(),["sft","terminal","bonus"].map(a=>ch[a]+" / "+ch.n));
        assert.equal(await p.locator("#level option").count(),ch.n);
      }
      if(k){
        await p.check("#strict");
        assert.equal(await p.locator("#level option").count(),summary.windows[k].prefix.all.n);
        await p.uncheck("#strict");
      }else{
        assert(await p.locator("#strict").isDisabled());
      }
      for(const [choice,label] of [["21","bonus-terminal"],["20","bonus-sft"],["10","terminal-sft"]]){
        await select("compare",choice);
        for(const [filter,key] of [["new","new"],["lost","lost"]]){
          await select("filter",filter);
          const rows=await p.locator("#level option").evaluateAll(opts=>opts.map(x=>x.value));
          assert.deepEqual(rows,summary.windows[k][label][key]);
          assert.equal(await p.locator("#viewer").isVisible(),!!rows.length);
        }
        await select("filter","all");
      }
      await click("case");await click("next");await ok();
      assert.equal(await p.inputValue("#step"),"1");
      await click("prev");await rewind();
      if(k===0){
        const cap=await p.getAttribute("#step","max");
        await p.locator("#step").fill(cap);await ok();
        assert(await p.locator("#next").isDisabled());
        await rewind();
      }
    }
    if(0 in summary.windows){
      for(const [btn,level,offset] of [["openlp","lp85-c-04","7"],["openls","ls20-c-03","3"],["opensb","sb26-c-01","2"]]){
        await click(btn);await ok();
        assert.equal(await p.inputValue("#level"),level);
        assert.equal(await p.inputValue("#step"),offset);
        assert.equal(new Set(await p.locator(".quote").allTextContents()).size,1);
        assert.equal(new Set(await p.locator(".next").allTextContents()).size,2);
        assert.equal(await p.locator("article .good").count(),1);
      }
      await p.evaluate(()=>{location.hash="#0/ls20-c-03/3"});
      await p.waitForFunction(()=>document.getElementById("level").value==="ls20-c-03");
      await ok();
    }
    await p.click('#quick button[data-k="5"]');await select("compare","21");await select("filter","better");
    if(await p.locator("#level option").count()){
      await ok();
      await p.screenshot({path:path.join(dst,"viewer-better.png")});
    }
    await click("case");await p.setViewportSize({width:390,height:844});await ok();
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await p.screenshot({path:path.join(dst,"viewer-mobile.png")});
    assert.deepEqual(errors,[]);
    console.log("Viewer passed all windows, scopes, contrasts, playback, and mobile checks.");
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
