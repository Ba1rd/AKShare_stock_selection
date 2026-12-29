// SCREENER_URL serves Flask. REPORT_PATH optionally verifies an inline offline export.
const assert = require("node:assert/strict")
const {chromium} = require("playwright")
const {pathToFileURL} = require("node:url")
const path = require("node:path")

async function test(browser, file) {
  const page = await browser.newPage({viewport: {width: 1440, height: 960}, locale: "zh-CN"})
  const $ = selector => page.locator(selector)
  const root = process.env.SCREENER_URL || "http://127.0.0.1:8765/"
  page.setDefaultTimeout(5000)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  page.on("request", req => {
    if (/^https?:/.test(req.url()) && (file || !req.url().startsWith(root))) errors.push(req.url())
  })
  const fits = async width => {
    await page.setViewportSize({width, height: 900})
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
  }
  let mode = "fresh", calls = 0
  if (file) {
    await page.goto(pathToFileURL(file).href)
    assert.equal(await $("#refresh").count(), 0)
    assert.match(await $("header").innerText(), /离线/)
  } else {
    await page.goto(root + "?demo")
    assert.equal(await $('a[href="/portfolio"]').count(), 1)
    for (const w of [1440, 1040, 961, 768, 390, 320]) await fits(w)
    await page.clock.install()
    await page.route("**/api/live", async route => {
      calls++
      if (mode === "failure") return route.fulfill({status: 503, json: {ok: false, stale: true}})
      const codes = await page.locator("[data-code]").evaluateAll(ns => ns.map(n => n.dataset.code))
      const quote = {code: "000001", name: "样本甲", industry: "银行", last: 12.34, r1: .10}
      await route.fulfill({json: {
        ok: true, stale: mode === "stale", session: "午休", source: "测试数据源", message: "",
        as_of: "2026-12-29 11:30:00", fetched_at: "2026-12-29 11:31:01", refresh_seconds: 60,
        index: {code: "000300", name: "沪深300", last: 3915 + calls, r1: .0123},
        count: 300, universe: 320, up: 175, flat: 5, down: 120, leaders: [quote],
        sectors: [{name: "<b>银行</b>", count: 10, r1: .02, breadth: .8, leader: "样本甲"}],
        quotes: Object.fromEntries(codes.map(code => [code, {...quote, code}]))
      }})
    })
    await $('a[href="/portfolio"]').click()
    await $("#quote-box").waitFor()
    assert.match(await $("#live").innerText(), /午休/)
    assert.match(await $("#live").innerText(), /测试数据源/)
    assert.match(await $("#live").innerText(), /11:30:00/)
    assert.match(await $("#quote-box").innerText(), /3916\.00/)
    assert.match(await $("#quote-box").innerText(), /<b>银行<\/b>/)
    if (await $("[data-code]").count()) assert.match(await $("[data-code]").first().innerText(), /12\.34/)
    await page.clock.fastForward(61000)
    await page.waitForFunction(() => document.querySelector("#quote-box").innerText.includes("3917.00"))
    mode = "stale"
    await $("#refresh").click()
    await page.waitForFunction(() => document.querySelector("#live").innerText.includes("过期"))
    mode = "failure"
    await $("#refresh").click()
    await page.waitForFunction(() => document.querySelector("#live").innerText.includes("失败"))
    assert.match(await $("#quote-box").innerText(), /3918\.00/)
    assert.equal(await $("#quote-box").isVisible(), true)
    if (await $("[data-code]").count()) assert.doesNotMatch(await $("[data-code]").first().innerText(), /12\.34/)
    const setHidden = hidden => page.evaluate(value => {
      Object.defineProperty(document, "hidden", {value, configurable: true})
      document.dispatchEvent(new Event("visibilitychange"))
    }, hidden)
    await setHidden(true)
    await page.clock.fastForward(130000)
    assert.equal(calls, 4)
    mode = "fresh"
    await setHidden(false)
    await page.waitForFunction(() => document.querySelector("#quote-box").innerText.includes("3920.00"))
    assert.doesNotMatch(await $("#live").innerText(), /失败|过期/)
  }
  const data = JSON.parse(await $("#data").textContent())
  for (const key of ["selection", "validation", "continuous"]) {
    await $('button[aria-controls="' + key + '"]').click()
    const panel = $("#" + key)
    assert.equal(await panel.locator("tbody tr").count(), data.stages[key].accounts.length)
    assert.ok((await panel.innerText()).includes(data.stages[key].first))
    assert.ok((await panel.locator("tbody [data-choice]").innerText())
      .includes(data.stages[key].accounts.find(a => a.id === data.choice).label))
  }
  for (const width of [1440, 1200, 1024, 960, 900, 768, 640, 460, 390, 360, 320]) {
    await fits(width)
    if (process.env.PREVIEW && [390, 1440].includes(width)) {
      await page.screenshot({path:path.join(process.env.PREVIEW, (file ? "offline-" : "web-") + width + ".png"), fullPage:true})
    }
  }
  const plot = $("#curve")
  await plot.press("Home")
  assert.ok((await $("#point").innerText()).includes(data.curve[0].date))
  await plot.press("End")
  assert.ok((await $("#point").innerText()).includes(data.curve.at(-1).date))
  assert.deepEqual(errors, [])
  console.log(file ? "Offline portfolio passed" : "Portfolio UI and quote refresh passed")
  await page.close()
}

chromium.launch({channel: process.env.BROWSER_CHANNEL || "msedge"}).then(async browser => {
  try {
    if (!process.env.REPORT_PATH || process.env.SCREENER_URL) await test(browser)
    if (process.env.REPORT_PATH) await test(browser, process.env.REPORT_PATH)
  } finally { await browser.close() }
}).catch(e => {console.error(e); process.exitCode = 1})
