const { chromium } = require("playwright")
const assert = require("node:assert/strict")
const {pathToFileURL} = require('node:url')
const path = require("node:path")

async function check(browser,offline) {
  const page=await browser.newPage({viewport:{width:1440,height:1000},locale:"zh-CN"})
  const root=process.env.SCREENER_URL
  const errors=[]
  page.setDefaultTimeout(9000)
  page.on('pageerror',e=>errors.push(e.message))
  page.on("request",req=>{
    if(req.url().startsWith("http")&&(offline||!req.url().startsWith(root))) errors.push(req.url())
  })
  const g=s=>page.locator(s)
  const click=s=>g(s).click()
  const shot=async key=>{
    if(process.env.PREVIEW)await page.screenshot({path:path.join(process.env.PREVIEW,key+".png"),fullPage:true})
  }
  if (offline) await page.goto(pathToFileURL(process.env.REPORT_PATH).href)
  else {
    await page.goto(root+"?demo")
    for (const width of [1440,961,880,721,600,390,360,320]) {
      await page.setViewportSize({width,height:880})
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width,"header "+width)
      const nav=await g("header nav").evaluate(el=>[el.scrollWidth,el.clientWidth])
      assert.ok(nav[0]<=nav[1]+1,"header nav "+width+" "+nav)
    }
    await page.setViewportSize({width:1440,height:1000})
    await click('a[href="/rotation"]')
  }
  await g("#ranks tbody tr").first().waitFor()
  await page.evaluate(()=>document.fonts.ready)
  assert.match(await page.title(),/A 股量化研究台/)
  const data=await page.evaluate(()=>JSON.parse(document.querySelector("#data").textContent).as_of)
  assert.equal(await g("#signal").inputValue(),data)
  assert.equal(await g("#ranks tbody tr").count(),3)
  assert.equal(await g("#model option").count(),22)
  assert.equal(await g("#model").inputValue(),"quant_xgb")
  assert.ok((await g("#atDate").textContent()).includes("仓位"))
  const fitted=await g("#ranks tbody .ticker").allTextContents()
  await g("#model").selectOption("fixed_xgb")
  assert.deepEqual(await g("#ranks tbody .ticker").allTextContents(),fitted)
  await g("#model").selectOption("blind_xgb")
  await g("#model").selectOption("quant_xgb")
  assert.match(await g("#ranks tbody").textContent(),/未到/)
  assert.match(await g("#rankNote").innerText(),/16 只股票.*13 只/)
  await shot("desktop")
  const current=await g("#signal").inputValue()
  await g("#curve").focus()
  await page.keyboard.press("ArrowLeft")
  assert.notEqual(await g("#signal").inputValue(),current)
  await click("#nextDay")
  assert.equal(await g("#signal").inputValue(),current)
  await g("#model").selectOption("quant")
  await click('[data-phase="continuous"]')
  await g("#curve").press("Home")
  assert.equal(await g("#signal").inputValue(),"2023-12-29")
  await g("#curve").click({position:{x:258,y:70}})
  const q=await g("#ranks tbody .ticker").allTextContents()
  const signal=await g("#signal").inputValue()
  assert.notEqual(signal,"2023-12-29")
  await g("#model").selectOption("no_volume")
  assert.deepEqual(q,await g("#ranks tbody .ticker").allTextContents())
  assert.equal(signal,await g("#signal").inputValue())
  await g("#model").selectOption("net2")
  await g("#base").selectOption("legacy")
  await shot("selected")
  const download=page.waitForEvent("download")
  await click("#csv")
  const file=await download
  assert.ok(file.suggestedFilename().includes("net2"))
  await click('[data-view="comparison"]')
  assert.equal(await g("#compare tbody tr").count(),22)
  await shot("comparison")
  await click('button[data-key="quant_xgb"]')
  assert.equal(await g("#model").inputValue(),"quant_xgb")
  await click('[data-view="evidence"]')
  assert.equal(await g("#joint tbody tr").count(),9)
  assert.equal(await g("#tieTable tbody tr").count(),7)
  assert.match(await g("#tieTable").innerText(),/724/)
  await shot("evidence")
  for(const width of [1280,1040,900,768,640,440,390,360,320]){
    await page.setViewportSize({width,height:850})
    for(const key of ["comparison","evidence","replay"]){
      await click('[data-view="'+key+'"]')
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width,width+" "+key)
    }
    if(width===390)await shot("mobile")
  }
  await g("#curve").press("End")
  assert.equal(await g("#signal").inputValue(),data)
  assert.deepEqual(errors,[])
  await page.close()
  console.log(offline?'offline passed':'Flask passed')
}
chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge'}).then(async browser=>{
  try{
    if(process.env.SCREENER_URL||!process.env.REPORT_PATH) {
      process.env.SCREENER_URL ||= "http://127.0.0.1:8765/"
      await check(browser,false)
    }
    if(process.env.REPORT_PATH) await check(browser,true)
  }finally{await browser.close()}
}).catch(e=>{console.error(e);process.exitCode=1})
