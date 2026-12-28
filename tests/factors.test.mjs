import test from 'node:test'
import assert from 'node:assert/strict'
import { factorCells, factorHeaders, factorView, ratioText } from '../static/factors.js'

const example = {
  volume: { state:'放量', direction:'上涨', ratio:1.65, current:33000, previous_mean:20000 },
  market: { state:'偏牛', close:4200, ma20:4100, ma60:4000, ret20:0.031, relative20:-0.004 },
  etfs: [
    {symbol:'510050', name:'上证50', state:'偏强', score:2, ret20:0.034,
     gap:0.012, volume_ratio:1.23, drawdown20:0, excess20:.003, source:'演示'},
    {symbol:'510500', name:'中证500', state:'未知', score:null, ret20:null, gap:null,
     volume_ratio:null, drawdown20:null, excess20:null, source:null},
  ],
}

test('separate null from zero and show the selected model in the research pane', () => {
  assert.equal(ratioText(null), '—')
  assert.equal(ratioText(0), '0.00×')
  const view = factorView(example, 'full@35')
  assert.match(view, /1\.65×/)
  assert.match(view, /35%/)
  assert.match(view, /偏牛/)
  assert.match(view, /未知/)
  assert.doesNotMatch(view, /NaN|undefined|null/)
})

test('CSV fields preserve the per-fund code, volume, returns and unknown state', () => {
  const names = factorHeaders(example)
  const values = factorCells(example)
  assert.equal(names.length, values.length)
  const row = Object.fromEntries(names.map((key,i) => [key, values[i]]))
  assert.equal(row['510050评分'], 2)
  assert.equal(row['510050量比'], 1.23)
  assert.equal(row['510500评分'], '')
  assert.equal(row['510500状态'], '未知')
  assert.equal(row['大盘状态'], '偏牛')
  assert.equal(row['20日量比'], 1.65)
})
