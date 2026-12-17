import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser=await chromium.launch({executablePath:process.env.CHROME||"/usr/bin/google-chrome",
  args:["--enable-unsafe-swiftshader","--use-angle=swiftshader","--disable-background-networking"]});
try{
 const page=await browser.newPage({viewport:{width:1280,height:800}});
 const errors=[];
 page.on("pageerror",e=>errors.push(String(e)));
 page.on("console",m=>{if(m.type()==="error")errors.push(m.text());if(["error","warning"].includes(m.type()))console.log(m.text().slice(0,250));});
 page.on("response",r=>{if(!r.ok())errors.push(r.url())});
 const base="http://127.0.0.1:"+(process.env.PORT||"8802");
 await page.route("**/*",route=>route.request().url().startsWith(base+"/")?route.continue():route.abort());
 await page.goto(base);
 await page.waitForFunction(()=>window.reality?.ready||window.reality?.errors.length,null,{timeout:90000});
 const state=()=>page.evaluate(()=>window.reality);
 console.log(await state());
 assert.ok((await state()).ready);
 if(process.env.CHECK_EGO)assert.equal((await state()).egoModel,process.env.CHECK_EGO);
 const shot=async name=>{
   await page.waitForFunction(()=>{
     const node=document.querySelector(window.reality.mode==="compare"?"#rectified":"#front");
     return node.complete&&node.naturalWidth>0&&node.style.visibility==="visible"&&
       node.src.endsWith("/"+window.reality.seq+".jpg");
   });
   await page.screenshot({path:(process.env.CHECK_SHOTS||"results")+"/"+name+".jpg",quality:90});
 };
 await shot("chase");
 await page.click('#play');
 const time=(await state()).time;
 await page.waitForFunction(time=>window.reality.time!==time,time);
 await page.click('#play');
 assert.equal((await state()).playing,false);
 await page.locator("#timeline").evaluate(el=>{el.value=(+el.min+.45*(el.max-el.min));el.dispatchEvent(new Event('input'))});
 await page.waitForFunction(()=>Math.abs(window.reality.time-Number(document.querySelector("#timeline").value))<.001);
 for(const mode of ["top","orbit","free","chase"]){
   await page.click('[data-mode="'+mode+'"]');
   assert.equal((await state()).mode,mode);
   if(mode==="top"||mode==="orbit")await shot(mode);
 }
 if(await page.isEnabled("#objects")){
   await page.check("#objects");
   assert.equal(await page.isChecked("#mesh"),true);
   const seek=async seconds=>{
     await page.locator("#timeline").evaluate((el,time)=>{el.value=time;el.dispatchEvent(new Event('input'))},seconds);
     await page.waitForFunction(t=>Math.abs(window.reality.time-t)<.001,seconds);
   };
   await seek(19.5);
   await page.waitForFunction(()=>document.querySelector("#legend").textContent.includes("motorcycle"));
   await shot("motorcycle");
   await seek(28);
   await page.waitForFunction(()=>document.querySelector("#legend").textContent.includes("car"));
   await shot("semantic");
   await page.uncheck("#mesh");
   await shot("isolated");
   await page.check("#mesh");
   await page.uncheck("#objects");
   assert.equal(await page.isChecked("#mesh"),true);
   await shot("late");
   await seek(22.3);
   await page.uncheck("#road");
 }
 await page.click('[data-mode="compare"]');
 await page.waitForFunction(()=>document.querySelector("#rectified").naturalWidth>0);
 await shot("compare");
 await page.locator("#wipe").evaluate(el=>{el.value=0;el.dispatchEvent(new Event('input'))});
 await shot("reprojected");
 await page.click('[data-mode="chase"]');
 await page.uncheck("#mesh");await page.check("#points");
 await shot("points");
 assert.ok((await state()).samples>0);
 assert.deepEqual(errors,[]);
 if(process.env.CHECK_EGO==="juniper"){
   await page.route("**/scene/ego/model.glb",route=>route.fulfill({status:200,body:"Invalid GLB"}));
   await page.reload();
   await page.waitForFunction(()=>window.reality?.ready||window.reality?.errors.length,null,{timeout:90000});
   assert.ok((await state()).ready);
   assert.equal((await state()).egoModel,"generic");
   assert.equal(await page.locator("#ego-credit").isVisible(),false);
   assert.deepEqual(errors,[]);
 }
 console.log("Viewer passed");
}finally{await browser.close()}
