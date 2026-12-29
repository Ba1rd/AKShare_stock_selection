// SCREENER_URL for Flask, REPORT_PATH for a standalone v7 file, PREVIEW for screenshots.
const { chromium } = require("playwright")
const assert = require("node:assert/strict")
const { pathToFileURL } = require("node:url")
const path = require("node:path")

async function check(browser, file) {
  const root = process.env.SCREENER_URL || "http://127.0.0.1:8765/"
  const page = await browser.newPage({ viewport: { width: 1440, height: 980 }, locale: "zh-CN" })
  page.setDefaultTimeout(4500)
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  page.on("request", req => {
    if (req.url().startsWith("http") && (file || !req.url().startsWith(root))) errors.push(req.url())
  })
  const $ = s => page.locator(s)
  const fits = async width => {
    await page.setViewportSize({width, height: 900})
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
  }
  if (file) await page.goto(pathToFileURL(file).href)
  else {
    await page.goto(root + "?demo")
    assert.equal(await $('a[href="/adaptive"]').count(), 1, "home links to v7 once")
    for (const w of [1440, 961, 721, 390, 320]) {
      await fits(w)
      assert.match(await $('a[href="/adaptive"]').innerText(), /风格/)
    }
    await $('a[href="/adaptive"]').click()
  }
  await fits(1440)
  const data = JSON.parse(await $("#data").textContent())
  const header = await $("#signal").innerText()
  assert.ok(header.includes(data.as_of) && header.includes(data.market.style))
  assert.ok(header.includes(data.market.mode))
  const sectors = async (key, rows) => {
    const visible = $("#" + key + " .sectors tbody tr[data-item]:visible")
    assert.equal(await visible.count(), Math.min(5, rows.length))
    if (rows.length <= 5) return
    const toggle = $("#" + key + " [aria-expanded]")
    await toggle.click()
    assert.equal(await visible.count(), rows.length)
    assert.ok((await visible.last().innerText()).includes(rows.at(-1).name))
    await toggle.click()
    assert.equal(await visible.count(), 5)
  }
  await sectors("close", data.sectors)
  if (["dynamic", "trim"].includes(data.choice)) assert.match(header, /低波动.*短线.*对照/s)
  if (data.choice === "trim") assert.match(header, /10 个百分点.*提前减仓/s)
  if (data.intraday) {
    await $('[aria-controls="intraday"]').click()
    assert.ok(!(await $("#close").isVisible()))
    assert.ok((await $("#intraday").innerText()).includes(data.intraday.date))
    await sectors("intraday", data.intraday.sectors)
    assert.equal(await $("#signal").innerText(), header)
    await $('[aria-controls="close"]').click()
    assert.equal(await $("#close").isVisible(), true)
  }
  for (const key of ["selection", "continuous", "validation"]) {
    await $('[aria-controls="' + key + '"]').click()
    const stage = data.stages[key]
    const panel = $("#" + key)
    assert.ok((await panel.innerText()).includes(stage.first))
    assert.equal(await panel.locator("tbody tr").count(), stage.accounts.length)
    const chosen = stage.accounts.find(a => a.id === data.choice)
    const row = await panel.locator("tbody tr.selected").innerText()
    assert.ok(row.includes(chosen.label) && row.includes((chosen.net_return * 100).toFixed(2) + "%"))
    assert.ok(row.includes((chosen.max_drawdown * 100).toFixed(2) + "%"))
  }
  for (const width of [1280, 1024, 900, 768, 640, 440, 390, 360, 320, 1440]) {
    await fits(width)
    if (process.env.PREVIEW && [390, 1440].includes(width)) {
      await page.screenshot({path: path.join(process.env.PREVIEW, "adaptive-" + width + ".png"), fullPage: true})
    }
  }
  const curve = $("#curve")
  await curve.press("Home")
  assert.ok((await $("#point").innerText()).includes(data.curve[0].date))
  await curve.press("ArrowRight")
  assert.ok((await $("#point").innerText()).includes(data.curve[1].date))
  await curve.press("End")
  assert.ok((await $("#point").innerText()).includes(data.curve.at(-1).date))
  await curve.click({position:{x:170, y:90}})
  assert.ok(!(await $("#point").innerText()).includes(data.curve.at(-1).date))
  assert.deepEqual(errors, [])
  await page.close()
  console.log(file ? "adaptive offline passed" : "adaptive Flask passed")
}

chromium.launch({channel: process.env.BROWSER_CHANNEL || "msedge"}).then(async browser => {
  try {
    if (process.env.SCREENER_URL || !process.env.REPORT_PATH) await check(browser)
    if (process.env.REPORT_PATH) await check(browser, process.env.REPORT_PATH)
  } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
