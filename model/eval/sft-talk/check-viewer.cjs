"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs");
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const here=process.argv[2];
const previews=path.join(here,"tmp","pdfs");
const results=JSON.parse(fs.readFileSync(path.join(here,"evidence","windows357.json"),"utf8")).results;
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true,args:["--disable-gpu","--mute-audio"]});
 try{
   const p=await browser.newPage({viewport:{width:1280,height:1180}});
   p.setDefaultTimeout(6000);
   const errors=[];
   p.on("pageerror",e=>errors.push(String(e)));
   p.on("console",m=>{if(m.type()==="error") errors.push(m.text())});
   const sel=(id,opt)=>p.selectOption("#"+id,String(opt));
   const checkImg=()=>p.waitForFunction(()=>document.images.length===3&&[...document.images].every(e=>e.complete&&e.naturalWidth===64));
   const click=id=>p.click("#"+id);
   await p.goto(pathToFileURL(path.resolve("arc-handoff-test.html")).href);
   await checkImg();
   assert.equal(await p.inputValue("#level"),"ls20-c-04");
   await p.screenshot({path:path.join(previews,"review-desktop.png")});
   for(const k of [3,5,7]){
     await p.locator("#scores button").nth((k-3)/2).click();
     await click("case");
     assert.equal(await p.inputValue("#window"),String(k));
     assert.equal(await p.locator("#step").getAttribute("max"),String(k));
     assert.equal(await p.locator("#panes .pane").nth(1).locator(".steps button").count(),k);
     await click("next");await click("next");
     await checkImg();
     const snapshots=await p.locator(".pane img").evaluateAll(xs=>xs.map(x=>x.src));
     assert.equal(snapshots[1]===snapshots[2],k!==7);
     if(k===7) await p.screenshot({path:path.join(previews,"review-7.png")});
     await sel("third",5);await checkImg();
     await click("prev");assert.equal(await p.inputValue("#step"),"1");
     await click("reset");assert.equal(await p.inputValue("#step"),"0");
     for(const size of ["4","9"]){
       await sel("size",size);
       for(const src of ["all","official","custom"]){
         await sel("source",src);
         const group=results[k][size][src];
         for(const [filter,list] of [["gain",group.gained],["loss",group.lost],["all",null]]){
           await sel("outcome",filter);
           const items=await p.locator("#level option").evaluateAll(nodes=>nodes.map(x=>x.value));
           if(list)assert.deepEqual(items,list);
           else assert.equal(items.length,group.count);
         }
       }
       await sel("source","all");await p.check("#long");assert.equal(await p.locator("#level option").count(),132);
       await p.uncheck("#long");
       for(const [kind,id] of [["switched","switched"],["same","identical"],["short","shorter"]]){
         await sel("kind",kind);assert.equal(await p.locator("#level option").count(),results[k][size][id].count);
       }
       await sel("kind","all");
     }
   }
   await sel("level","vc33-c-01");assert.equal(await p.locator("#step").getAttribute("max"),"3");
   await sel("kind","short");await p.check("#long");assert.equal(await p.locator("#viewer").isVisible(),false);
   await click("case");await p.setViewportSize({width:390,height:844});
   await checkImg();
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   await p.screenshot({path:path.join(previews,"review-mobile.png")});
   assert.deepEqual(errors,[]);
   console.log("Passed all handoff filters, three starting points, the case study, budget, image and mobile checks.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
