import test from 'node:test'
import assert from 'node:assert/strict'
import { chartWindow } from '../static/chart.js'

function history(days) {
  return Array.from({ length: days }, (_, i) => ({
    date: new Date(Date.UTC(2026, 0, i + 1)).toISOString().slice(0, 10),
    open: i + .5, high: i + 1.5, low: i + .4, close: i + 1, volume: i + 100
  }))
}

test('changing the visible period preserves the moving averages of the same day', () => {
  const bars = history(140)
  const short = chartWindow(bars, 20)
  const long = chartWindow(bars, 120)
  assert.equal(short.rows.length, 20)
  assert.equal(long.rows.length, 120)
  assert.equal(short.rows[0].close, 121)
  assert.equal(short.rows[0].ma5, 119)
  assert.equal(short.rows[0].ma20, 111.5)
  assert.deepEqual(short.rows, long.rows.slice(-20))
  assert.deepEqual(bars, history(140))
})

test('short histories do not show a moving average before its first full window', () => {
  const { rows } = chartWindow(history(20), 60)
  assert.equal(rows.length, 20)
  assert.equal(rows[3].ma5, null)
  assert.equal(rows[4].ma5, 3)
  assert.equal(rows[18].ma20, null)
  assert.equal(rows[19].ma20, 10.5)
})

test('the scale includes visible wicks and moving averages but ignores older extremes', () => {
  const bars = history(40)
  bars[0].high = 1000
  bars[0].volume = 50000
  const { min, max, maxVolume } = chartWindow(bars, 20)
  assert.ok(min <= 11.5 && min > 0)
  assert.ok(max >= 40.5 && max < 60)
  assert.equal(maxVolume, 139)
})

test('a single unchanged price and zero volume still have usable scales', () => {
  const { min, max, maxVolume } = chartWindow([
    { date: '2026-01-07', open: 6, high: 6, low: 6, close: 6, volume: 0 }
  ], 60)
  assert.ok(min < 6 && max > 6)
  assert.equal(maxVolume, 0)
  assert.deepEqual(chartWindow([], 60).rows, [])
})
