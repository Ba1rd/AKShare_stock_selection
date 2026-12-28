// Keep the previous closes when switching the viewport so MA values never restart.
export function chartWindow(bars, period) {
  function mean(end, size) {
    if (end < size) return null
    return bars.slice(end - size, end).reduce((sum, b) => sum + b.close, 0) / size
  }
  const first = Math.max(0, bars.length - period)
  const rows = bars.slice(first).map((bar, i) => ({
    ...bar,
    ma5: mean(first + i + 1, 5),
    ma20: mean(first + i + 1, 20)
  }))
  if (!rows.length) return { rows }
  const prices = rows.flatMap(b => [b.low, b.high, b.ma5, b.ma20]).filter(Number.isFinite)
  const low = Math.min(...prices)
  const high = Math.max(...prices)
  const pad = Math.max((high - low) * .065, .025)
  return {
    rows, min: low - pad, max: high + pad,
    maxVolume: Math.max(...rows.map(b => b.volume))
  }
}

const up = '#dc4249', down = '#008975', blue = '#245ee6'
const grid = '#e3eaf3', ink = '#152339'
const color = b => b.close >= b.open ? up : down
const price = amount => amount.toFixed(2)
let gradientId = 0

function element(parent, tag, attributes, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value)
  if (text != null) node.textContent = text
  parent.append(node)
  return node
}

function drawPlot(svg, data, mode, width, height) {
  const { rows, min, max, maxVolume } = data
  const last = rows.at(-1)
  const left = 2, right = width - Math.max(52, price(max).length * 7 + 12)
  const top = 12, bottom = height - 96, baseline = height - 26
  const step = (right - left) / rows.length
  const barWidth = Math.min(20, Math.max(1, step * .67))
  const x = i => left + (i + .5) * step
  const y = p => top + (max - p) / (max - min) * (bottom - top)
  const line = mode === 'line'
  const accent = line ? blue : color(last)
  const lastY = y(last.close)
  const axis = (px, py, value, anchor = 'end', fill = '#65768e') =>
    element(svg, 'text', { x: px, y: py + 4, fill, 'text-anchor': anchor }, value)
  const horizontal = py => element(svg, 'line', {
    x1: left, x2: right, y1: py, y2: py, stroke: grid
  })

  for (let i = 0; i <= 4; i++) {
    const p = max - i * (max - min) / 4
    horizontal(y(p))
    if (Math.abs(y(p) - lastY) > 18) axis(width - 3, y(p), price(p))
  }
  horizontal(baseline)
  const peak = maxVolume >= 10000 ? (maxVolume / 10000).toFixed(maxVolume < 1e6 ? 1 : 0) + '万' : maxVolume
  axis(width - 3, bottom + 12, peak + '手')
  axis(width - 3, baseline - 6, '成交量')
  const divisions = Math.min(rows.length - 1, Math.floor((right - left) / 76))
  for (let j = 0; j <= divisions; j++) {
    const i = divisions ? Math.round((rows.length - 1) * j / divisions) : 0
    element(svg, 'line', { x1: x(i), x2: x(i), y1: top, y2: baseline, stroke: '#eff3f8' })
    axis(Math.max(19, x(i)), height - 10, rows[i].date.slice(5), 'middle')
  }

  const path = key => rows.map((b, i) => b[key] == null ? '' : `${x(i)},${y(b[key])}`).filter(Boolean).join(' ')
  if (line) {
    const id = `close-fill-${++gradientId}`
    const gradient = element(svg, 'linearGradient', { id, x2: 0, y2: 1 })
    element(gradient, 'stop', { offset: '0%', 'stop-color': blue, 'stop-opacity': .16 })
    element(gradient, 'stop', { offset: '100%', 'stop-color': blue, 'stop-opacity': .015 })
    const points = path('close')
    element(svg, 'polygon', {
      points: `${x(0)},${bottom} ${points} ${x(rows.length - 1)},${bottom}`, fill: `url(#${id})`
    })
    element(svg, 'polyline', { points, stroke: blue, 'stroke-width': 2, fill: 'none' })
    element(svg, 'circle', { cx: x(rows.length - 1), cy: lastY, r: 3, fill: blue })
  }
  rows.forEach((b, i) => {
    const bar = { x: x(i) - barWidth / 2, width: barWidth, fill: color(b) }
    const volumeHeight = b.volume / (maxVolume || 1) * (baseline - bottom - 12)
    element(svg, 'rect', { ...bar, y: baseline - volumeHeight, height: volumeHeight, opacity: .68 })
    if (line) return
    element(svg, 'line', { x1: x(i), x2: x(i), y1: y(b.high), y2: y(b.low), stroke: bar.fill })
    const body = Math.max(1.2, Math.abs(y(b.open) - y(b.close)))
    element(svg, 'rect', { ...bar, y: (y(b.open) + y(b.close) - body) / 2, height: body })
  })
  for (const [key, stroke] of [['ma5', '#e69a19'], ['ma20', '#7756d8']]) {
    element(svg, 'polyline', { points: path(key), stroke, 'stroke-width': 1.55, fill: 'none' })
  }

  element(svg, 'line', {
    x1: left, x2: right, y1: lastY, y2: lastY, stroke: accent, 'stroke-dasharray': '4 3', opacity: .72
  })
  element(svg, 'rect', { x: right, y: lastY - 10, width: width - right, height: 20, rx: 3, fill: accent })
  axis((width + right) / 2, lastY, price(last.close), 'middle', 'white')

  attachCursor(svg, { rows, width, left, right, top, baseline, x, y, step, line })
}

function attachCursor(svg, { rows, width, left, right, top, baseline, x, y, step, line }) {
  const cursor = element(svg, 'g', { 'pointer-events': 'none' })
  let index = rows.length - 1
  function select(i, visible = true) {
    index = Math.max(0, Math.min(rows.length - 1, i))
    const b = rows[index], px = x(index), py = y(b.close)
    const details = [
      ['开盘', price(b.open)], ['收盘', price(b.close)], ['最高', price(b.high)],
      ['最低', price(b.low)], ['成交量', b.volume.toLocaleString('zh-CN') + ' 手']
    ]
    svg.setAttribute('aria-valuenow', index + 1)
    svg.setAttribute('aria-valuetext', [b.date, ...details.map(d => d.join(' '))].join('，'))
    cursor.replaceChildren()
    if (!visible) return
    element(cursor, 'path', { d: `M${px} ${top}V${baseline}M${left} ${py}H${right}`,
      stroke: '#667c99', 'stroke-dasharray': '3 3', fill: 'none' })
    element(cursor, 'circle', { cx: px, cy: py, r: 4, fill: line ? blue : color(b), stroke: 'white' })
    const tipX = px < width / 2 ? width - 144 : 2
    const tip = element(cursor, 'g', { transform: `translate(${tipX},7)`, fill: ink })
    element(tip, 'rect', { width: 142, height: 134, rx: 6, fill: 'white', 'fill-opacity': .97, stroke: '#ccd6e3' })
    element(tip, 'text', { x: 10, y: 20, 'font-weight': 600 }, b.date)
    details.forEach(([label, value], j) => {
      element(tip, 'text', { x: 10, y: 41 + j * 20, fill: '#65768e' }, label)
      element(tip, 'text', { x: 132, y: 41 + j * 20, 'text-anchor': 'end' }, value)
    })
  }
  const hide = () => select(rows.length - 1, false)
  hide()
  svg.onpointerdown = svg.onpointermove = event => {
    const bounds = svg.getBoundingClientRect()
    const px = (event.clientX - bounds.left) * width / bounds.width
    const next = Math.floor((px - left) / step)
    if (index !== next || !cursor.hasChildNodes()) select(next)
  }
  svg.onpointerleave = event => { if (event.pointerType !== 'touch') hide() }
  svg.onblur = svg.onpointercancel = hide
  svg.onkeydown = event => {
    if (event.key === 'Escape') return hide()
    const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: rows.length - 1 }
    if (Object.hasOwn(next, event.key)) {
      event.preventDefault()
      select(next[event.key])
    }
  }
}

export function drawChart(container, bars, { period = 60, mode = 'candles' } = {}) {
  const data = chartWindow(bars, period)
  container.replaceChildren()
  if (!data.rows.length) return () => {}
  const svg = element(container, 'svg', {
    width: '100%', height: '100%', 'font-size': 11.5,
    'font-family': 'Arial, Microsoft YaHei, sans-serif', 'stroke-linejoin': 'round',
    style: 'display:block;touch-action:pan-y;cursor:crosshair;user-select:none;font-variant-numeric:tabular-nums',
    tabindex: 0, role: 'slider', 'aria-label': '每日行情，按左右方向键查看',
    'aria-valuemin': 1, 'aria-valuemax': data.rows.length
  })
  function render() {
    const width = container.clientWidth, height = container.clientHeight
    if (!width || !height) return
    const viewBox = `0 0 ${width} ${height}`
    if (svg.getAttribute('viewBox') === viewBox) return
    svg.setAttribute('viewBox', viewBox)
    svg.setAttribute('aria-orientation', 'horizontal')
    svg.replaceChildren()
    drawPlot(svg, data, mode, width, height)
  }
  render()
  const observer = new ResizeObserver(render)
  observer.observe(container)
  return () => {
    observer.disconnect()
    svg.remove()
  }
}
