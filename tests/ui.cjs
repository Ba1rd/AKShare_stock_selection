// Run against the local server with Playwright and Edge (or BROWSER_CHANNEL=chrome).
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')

async function check(browser) {
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  const ready = () => page.waitForSelector('#run:enabled')
  const ui = selector => page.locator(selector)
  const url = process.env.SCREENER_URL || 'http://127.0.0.1:8765/'
  await page.goto(url + '?demo')
  await ready()
  assert.equal(await ui('#rows tr').count(), 8)
  await ui('#end').fill('')
  await ui('#favorites').click()
  await ready()
  if (await ui('#title').textContent() === '我的自选股') {
    if (await ui('#rows tr').count()) errors.push('Old results visible in empty favorites')
  }
  await page.reload()
  await ready()
  await ui('#edit').click()
  await ui('#symbols').fill('000001,399001')
  await ui('#poolForm .primary').click()
  await ready()
  if (!await ui('#poolDialog').isVisible() || !(await ui('#inputError').textContent()).includes('399001')) {
    errors.push('Invalid A-share prefix saved')
  }
  await page.evaluate(() => localStorage.clear())
  await page.reload()
  await ready()
  await ui('#end').fill('2026-11-19')
  await ui('#run').click()
  await ready()
  const expected = (await ui('.score').allTextContents()).filter(n => Number(n) >= 55)
  await ui('#min').selectOption('55')
  if ((await ui('#rows tr').count()) !== expected.length) errors.push('Score filter disagrees with displayed values')
  assert.deepEqual(errors, [])

  await ui('#min').selectOption('0')
  await ui('#history').click()
  await page.waitForSelector('.records tbody tr')
  assert.equal(await ui('.records tbody tr').count(), 20)
  await ui('#quotes').click()
  await ui('[data-kind=line]').click()
  await ui('[data-days="120"]').click()
  assert.equal(await ui('#chart svg').count(), 1)
  await ui('#star').click()
  await ui('#favorites').click()
  await ready()
  assert.equal(await ui('#rows tr').count(), 1)
  await page.reload()
  await ready()
  assert.equal(await ui('#nStars').textContent(), '1')
  await ui('#edit').click()
  await ui('#symbols').fill('600000 000001，600000')
  await ui('#poolForm .primary').click()
  await ready()
  assert.equal(await ui('#rows tr').count(), 2)
  await ui('[data-sort=symbol]').click()
  assert.equal(await ui('#rows tr').first().getAttribute('data-code'), '600000')
  const pending = page.waitForEvent('download')
  await ui('#download').click()
  const csv = await pending
  assert.match(csv.suggestedFilename(), /离线演示/)
  assert.match(readFileSync(await csv.path(), 'utf8'), /000001/)
  for (const width of [1440, 960, 800, 390, 320]) {
    await page.setViewportSize({ width, height: 800 })
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
  }
  await page.route('**/api/screen', r => r.fulfill({json: {
    rows: [], errors: [{symbol: '600000', message: '模拟源超时'}]
  }}))
  await ui('#mode').selectOption('live')
  await ready()
  assert.equal(await ui('#rows tr').count(), 0)
  assert.match(await ui('#issues').textContent(), /模拟源超时/)
  assert.ok(await ui('#demo').isHidden())
  assert.deepEqual(errors, [])
  console.log('UI checks passed')
}

chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge' }).then(async browser => {
  try { await check(browser) } finally { await browser.close() }
}).catch(err => { console.error(err); process.exitCode = 1 })
