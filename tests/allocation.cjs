// SCREENER_URL points at Flask. REPORT_PATH checks an additional standalone export.
const assert = require("node:assert/strict")
const {chromium} = require("playwright")
const {pathToFileURL} = require("node:url")
const path = require("node:path")

async function test(browser, file) {
  const page = await browser.newPage({viewport: {width: 1440, height: 960}, locale:"zh-CN"})
  const $ = id => page.locator(id)
  const root = process.env.SCREENER_URL || "http://127.0.0.1:8765/"
  const errors = []
  page.setDefaultTimeout(5000)
  page.on("pageerror", error => errors.push(error.message))
  page.on("request", req => {
    if (/^https?:/.test(req.url()) && (file || !req.url().startsWith(root))) errors.push(req.url())
  })
  let calls = 0
  if (file) {
    await page.goto(pathToFileURL(file).href)
    assert.match(await $("header").innerText(), /离线/)
    assert.equal(await $("#refresh").count(), 0)
  } else {
    await page.clock.install()
    await page.route("**/api/live", async route => {
      calls++
      if (calls > 2) return route.fulfill({status:503, json:{ok:false, stale:true}})
      const codes = await $("[data-code]").evaluateAll(ns => ns.map(n => n.dataset.code))
      const quote = {name:"样本", industry:"银行", last:12.34, r1:.01}
      await route.fulfill({json:{
        ok:true, stale:false, session:"午休", source:"样本行情", message:"",
        as_of:"2026-12-29 11:30:00", refresh_seconds:60,
        index:{code:"000300", name:"沪深300", last:3915 + calls, r1:.0123},
        count:300, universe:320, up:175, flat:5, down:120, leaders:[], sectors:[],
        quotes:Object.fromEntries(codes.map(code => [code, {...quote, code}]))
      }})
    })
    await page.goto(root + "?demo")
    assert.equal(await $('a[href="/allocation"]').count(), 1)
    await $('a[href="/allocation"]').click()
    await $("#quote-box").waitFor()
    const frozen = await $("#comparison").innerText()
    assert.match(await $("#live").innerText(), /3916\.00/)
    if (await $("[data-code]").count()) assert.match(await $("[data-code]").first().innerText(), /12\.34/)
    await page.clock.fastForward(61000)
    await page.getByText("3917.00", {exact:true}).waitFor()
    await $("#refresh").click()
    await page.getByText(/刷新失败/).waitFor()
    if (await $("[data-code]").count()) assert.doesNotMatch(await $("[data-code]").first().innerText(), /12\.34/)
    assert.equal(await $("#comparison").innerText(), frozen)
  }
  const data = JSON.parse(await $("#data").textContent())
  const model = data.accounts.find(a => a.id === data.choice)
  const pct = v => (v * 100).toFixed(2) + "%"
  const chart = $("#curve")
  await chart.press("Home")
  assert.ok((await $("#point").innerText()).includes(data.curve[0].date))
  await chart.press("ArrowRight")
  await page.getByRole("button", {name:"回撤", exact:true}).click()
  assert.equal(await $("#nav").innerText(), pct(data.curve[1].drawdown))
  await chart.press("End")
  assert.ok((await $("#point").innerText()).includes(data.as_of))
  assert.equal(await $("#trend").innerText(), pct(data.curve.at(-1).trend))
  await page.getByRole("button", {name:"净值", exact:true}).click()
  assert.equal(await $("#nav").innerText(), data.curve.at(-1).nav.toFixed(4))
  assert.equal(await $("#accounts tbody tr").count(), data.accounts.length)
  assert.ok((await $("#accounts [data-choice]").innerText()).includes(pct(model.stress)))
  assert.ok((await $("#accounts [data-choice]").innerText()).includes(pct(model.stress_dd)))
  const fixed = data.accounts.find(a => a.id === "fixed")
  const filter = page.getByRole("checkbox", {name:"只看同时达标的方案"})
  assert.equal(await filter.count(), 1)
  await filter.check()
  const list = data.accounts.filter(a => a.id === "fixed" ||
    (a.net_return > fixed.net_return && a.max_drawdown <= fixed.max_drawdown))
  assert.deepEqual(await $("#accounts tbody tr:visible th").allInnerTexts(), list.map(a => a.label))
  await filter.uncheck()
  assert.equal(await $("#accounts tbody tr:visible").count(), data.accounts.length)
  for (const width of [1440,1200,1024,960,900,768,640,460,390,360,320]) {
    await page.setViewportSize({width,height:900})
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
    if (process.env.PREVIEW && [390,1440].includes(width)) {
      await page.screenshot({path:path.join(process.env.PREVIEW,
        (file ? "offline-" : "web-") + width + ".png"), fullPage:true})
    }
  }
  assert.deepEqual(errors, [])
  console.log(file ? "Offline allocation passed" : "Allocation and live refresh passed")
  await page.close()
}

chromium.launch({channel: process.env.BROWSER_CHANNEL || "msedge"}).then(async browser => {
  try {
    if (!process.env.REPORT_PATH || process.env.SCREENER_URL) await test(browser)
    if (process.env.REPORT_PATH) await test(browser, process.env.REPORT_PATH)
  } finally { await browser.close() }
}).catch(error => {console.error(error); process.exitCode = 1})
