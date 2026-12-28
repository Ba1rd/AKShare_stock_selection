const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const { pathToFileURL } = require('node:url')
const fs = require('node:fs')

async function check(browser, offline) {
  const page = await browser.newPage({ viewport: {width: 1440, height: 960} })
  const errors = []
  const external = []
  const $ = s => page.locator(s)
  page.on('pageerror', e => errors.push(e.message))
  const base = process.env.SCREENER_URL || 'http://127.0.0.1:8765/'
  page.on('request', req => {
    if (req.url().startsWith('http') && (offline || !req.url().startsWith(base))) external.push(req.url())
  })
  if (offline) await page.goto(pathToFileURL(process.env.REPORT_PATH).href)
  else {
    await page.goto(base + '?demo')
    await page.waitForSelector('#run:enabled')
    for (const width of [320,390,721,760,840,940,1280]) {
      await page.setViewportSize({width,height:840})
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),width)
    }
    await page.setViewportSize({width:1440,height:960})
    await $('a[href="/research"]').click({timeout:5000})
  }
  await page.waitForSelector('#performance tbody tr',{timeout:5000})
  assert.match(await $('#performance').textContent(),/27\.37%/)
  assert.match(await $('#performance tbody tr').first().textContent(),/量价与大盘/)
  assert.equal(await $('#curve path[data-series]').count(),4)
  assert.equal(await $('#currentDate').textContent(),'2026-12-28')
  assert.equal(await $('#recommendations .codes').count(),3)
  assert.equal(await $('#international tbody tr').count(),offline?6:5)
  const capture = async prefix => {
    if (process.env.SHOT_DIR && offline)
      await page.screenshot({path: process.env.SHOT_DIR+'/'+prefix+'.png',fullPage:true})
  }
  await capture('report')
  await $('#stage').selectOption('continuous')
  assert.match(await $('#performance').textContent(),/8\.19%/)
  await $('#scenario').selectOption('moderate')
  assert.match(await $('#performance').textContent(),/10\.35%/)
  await $('#scenario').selectOption('stress')
  assert.match(await $('#performance').textContent(),/41\.75%/)
  await $('#scenario').selectOption('zero')
  assert.match(await $('#performance').textContent(),/106\.34%/)
  await $('#metric').selectOption('drawdown')
  await $('#cursor').press('Home')
  assert.equal(await $('#currentDate').textContent(),'2024-01-02')
  assert.match(await $('#signalDay').textContent(),/2023-12-29/)
  await $('#nextDay').click()
  assert.equal(await $('#currentDate').textContent(),'2024-01-03')
  await $('#stage').selectOption('selection')
  assert.equal(await $('#currentDate').textContent(),'2025-12-31')
  assert.match(await $('#styleTable').textContent(),/偏熊·缩量.*42\.95%/)
  await $('#styleGroup').selectOption('style')
  assert.match(await $('#styleTable').textContent(),/高标集中.*41\.35%/)
  assert.match(await $('#difference').textContent(),/28 .*?-7\.93.*?-17\.10.*?3\.02/)
  assert.match(await $('#compare').textContent(),/18\/53.*?21\/74/)
  await $('#volumeWindow').selectOption('liquidity')
  assert.match(await $('#difference').textContent(),/28 .*?6\.72.*?-0\.77.*?16\.70/)
  assert.match(await $('#conditions').textContent(),/138/)
  await $('#monthA').selectOption('2026-04')
  assert.match(await $('#compare').textContent(),/2026-04/)
  for (const [year, value] of [['2024','0.399'],['2025','0.730'],['2026','0.464']]) {
    await $('#horizon').selectOption(year)
    assert.ok((await $('#international tbody tr').first().textContent()).includes(value))
  }
  await $('#horizon').selectOption('60')
  assert.match(await $('#international').textContent(),/60/)
  await $('#instrument').selectOption('512480')
  assert.match(await $('#turns').textContent(),/2026/)
  assert.equal(await $('#turns tbody tr').count(),9)
  for (const width of [1440,1040,850,740,600,390,320]) {
    await page.setViewportSize({width,height:840})
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),width)
    assert.ok(await $('#curve').evaluate(node => node.clientWidth>210))
    if (width===390) await capture('report-mobile')
  }
  assert.deepEqual(errors,[])
  assert.deepEqual(external,[])
  await page.close()
  console.log(offline?'Offline report passed':'Web report passed')
}

chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge'}).then(async browser => {
  try {
    await check(browser,false)
    if (process.env.REPORT_PATH) await check(browser,true)
  } finally { await browser.close() }
}).catch(e=>{console.error(e); process.exitCode=1})
