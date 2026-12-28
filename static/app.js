import { drawChart } from './chart.js'
import { factorCells, factorHeaders, factorView, ratioText } from './factors.js'

const $ = id => document.getElementById(id)
const icons = {
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 5 2.2c-1.4 1-2 1.4-2 2.8 M12 17h.01',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v5 M12 7.5h.01',
  layers: 'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
  down: 'M6 9l6 6 6-6', close: 'M6 6l12 12M6 18L18 6',
  scan: 'M9 3H4v5m11-5h5v5M4 16v5h5m11-5v5h-5 M2 12h20',
  filter: 'M3 5h18M6 12h12M9 19h6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  candles: 'M6 3v4m0 9v5M3.5 7h5v9h-5zM16 2v3m0 7v8m-2.5-15h5v7h-5z',
  line: 'M3 18l6-8 5 4 7-10',
  star: 'M12 2.5l3 6.1 6.8 1-4.9 4.8 1.15 6.8L12 18l-6.05 3.2 1.15-6.8-4.9-4.8 6.8-1z'
}
const icon = name => `<svg class="icon" viewBox="0 0 24 24" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`
document.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = icon(el.dataset.icon) })

const names = {
  '600519': '贵州茅台', '300750': '宁德时代', '601318': '中国平安', '600036': '招商银行',
  '002594': '比亚迪', '000333': '美的集团', '688981': '中芯国际', '000001': '平安银行',
  '600000': '浦发银行', '601088': '中国神华', '000858': '五粮液', '600900': '长江电力',
  '601398': '工商银行', '600030': '中信证券', '300059': '东方财富', '002475': '立讯精密'
}
const defaults = ['600519', '300750', '601318', '600036', '002594', '000333', '688981', '000001']
const label = s => names[s] || (s.startsWith('6') ? '沪市 A 股' : /^[03]/.test(s) ? '深市 A 股' : '北交所')
const percent = x => (x * 100).toFixed(2) + '%'
const change = x => (x > 0 ? '+' : '') + percent(x)
const tone = x => x > 0 ? 'up' : x < 0 ? 'down' : ''
const score = x => (x * 100).toFixed(1)
const metric = (key, val) => `<div><small>${key}</small><strong>${val}</strong></div>`

const prefixes = $('symbols').dataset.prefixes.split(',')
const validCode = s => typeof s === 'string' && /^\d{6}$/.test(s) && prefixes.some(p => s.startsWith(p))

function readList(key, fallback) {
  try {
    const arr = JSON.parse(localStorage.getItem('ak.' + key))
    if (Array.isArray(arr) && arr.length && arr.length <= 20 && arr.every(validCode)) return arr
  } catch { /* Browser storage may be unavailable. */ }
  return fallback
}
function save(key, value) {
  try { localStorage.setItem('ak.' + key, JSON.stringify(value)) }
  catch { $('status').textContent = '浏览器未允许保存，仅本次生效' }
}
let pool = readList('pool', defaults)
const stars = new Set(readList('stars', []))
let favorites = false, rows = [], selected, period = 60, kind = 'candles'
let sort = 'score', direction = -1, loading = false, dispose
let pane = 'quotes', cutoff, mode, issues = []
const visibleRows = () => rows.filter(r => (!favorites || stars.has(r.symbol)) && Number(score(r.score)) >= Number($('min').value))
  .sort((a, b) => {
    if (a[sort] == null || b[sort] == null) return Number(a[sort] == null) - Number(b[sort] == null)
    return direction * (Number(a[sort]) - Number(b[sort]))
  })

async function post(path, body) {
  const response = await fetch('/api/' + path, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  })
  if (!response.headers.get('Content-Type')?.includes('application/json')) throw Error('服务暂时不可用，请稍后重试')
  const data = await response.json()
  if (!response.ok) throw Error(data.error || '请求失败')
  return data
}

function spark(row) {
  const values = row.bars.slice(-20).map(b => b.close)
  const lo = Math.min(...values), range = Math.max(...values) - lo
  const points = values.map((v, i) => `${i * 4 + 1},${range ? 25 - 22 * (v - lo) / range : 14}`).join(' ')
  const color = values.at(-1) >= values[0] ? '#dc4249' : '#008975'
  return `<svg aria-hidden="true" class="spark" viewBox="0 0 78 28">
    <polygon fill="${color}" opacity=".08" points="1,28 ${points} 77,28"/>
    <polyline points="${points}" stroke="${color}" fill="none" stroke-width="1.6" stroke-linejoin="round"/></svg>`
}

function renderRows() {
  const results = visibleRows()
  if (!results.includes(selected)) selected = results[0]
  $('nStars').textContent = stars.size
  $('poolSize').textContent = (favorites ? stars.size : pool.length) + ' 只'
  $('count').textContent = results.length
  $('download').disabled = !results.length || loading
  $('empty').hidden = !!results.length
  if (loading) $('empty').innerHTML = '<div class="spinner"></div>正在获取日线并计算评分…'
  else $('empty').textContent = favorites && !stars.size ? '点击股票旁的星标加入自选' :
    rows.length ? '没有符合条件的股票，请降低评分门槛' : '行情不可用，可重试或切换离线演示'
  document.querySelectorAll('[data-sort]').forEach(btn => {
    const active = btn.dataset.sort === sort
    btn.classList.toggle('sorted', active)
    btn.dataset.label ||= btn.textContent
    btn.textContent = btn.dataset.label + (active ? direction === 1 ? ' ↑' : ' ↓' : '')
    btn.closest('th').setAttribute('aria-sort', active ? direction === 1 ? 'ascending' : 'descending' : 'none')
  })
  $('rows').innerHTML = results.map(r => {
    const s = r.symbol, saved = stars.has(s)
    const note = r.stale ? ' · 延迟' : r.basis === '后复权' ? ' · 后复权' : ''
    return `<tr class="${selected === r ? 'selected' : ''}" data-code="${s}">
      <td><button class="star ${saved ? 'on' : ''}" aria-label="${saved ? '移出自选' : '加入自选'} ${s}">${icon('star')}</button></td>
      <td><button class="pick"><strong>${label(s)}</strong><small>${s}${note}</small></button></td>
      <td>${r.close.toFixed(2)}</td><td class="${tone(r.change)}">${change(r.change)}</td>
      <td class="trend">${spark(r)}</td>
      <td class="activity"><span class="ratio">${ratioText(r.volumeRatio)}</span><small>${r.signals.volume.state}</small></td>
      <td><strong class="score">${score(r.score)}</strong><div class="meter"><i style="width:${score(r.score)}%"></i></div></td>
    </tr>`
  }).join('')
  showDetail()
}

function showDetail() {
  dispose?.()
  const r = selected
  $('noStock').hidden = !!r
  $('content').hidden = !r
  if (!r) return
  $('name').textContent = label(r.symbol)
  $('code').textContent = r.symbol
  $('star').innerHTML = icon('star')
  $('star').className = 'star' + (stars.has(r.symbol) ? ' on' : '')
  $('star').setAttribute('aria-label', stars.has(r.symbol) ? '移出自选' : '加入自选')
  $('asOf').textContent = [r.date, r.source, r.basis, r.stale ? '可能停牌或延迟' : r.cached ? '缓存 ' + r.fetched_at.slice(11, 16) : ''].filter(Boolean).join(' · ')
  $('price').innerHTML = `<strong>${r.close.toFixed(2)}</strong> <span class="${tone(r.change)}">${change(r.change)}</span>`
  for (const tab of ['quotes', 'factors', 'history']) {
    $(tab).classList.toggle('current', pane === tab)
    $(tab).setAttribute('aria-pressed', pane === tab)
  }
  $('signalLine').hidden = pane !== 'quotes'
  $('signalLine').textContent = r.signals.volume.state + ' · 大盘' + r.signals.market.state + ' ›'
  $('factorPane').hidden = pane !== 'factors'
  $('quotePane').hidden = pane !== 'quotes'
  $('evalWindow').hidden = $('evalPane').hidden = pane !== 'history'
  if (pane === 'history') return verify(r)
  if (pane === 'factors') {
    $('factorPane').innerHTML = factorView(r.signals, r.model)
    $('factorPane').scrollTop = 0
    return
  }
  const bars = r.bars
  for (const n of [5, 20]) $('ma' + n).textContent = 'MA' + n + '  ' + (bars.slice(-n).reduce((s, b) => s + b.close, 0) / n).toFixed(2)
  $('volume').textContent = '成交量 ' + (bars.at(-1).volume / 10000).toFixed(2) + ' 万手'
  const span = Math.min(period, bars.length)
  $('stats').innerHTML = metric('次日上涨评分', score(r.score)) +
    metric(`近 ${span} 日区间涨跌`, change(r.close / bars.at(-span).close - 1)) +
    metric('训练样本', r.samples.toLocaleString('zh-CN'))
  dispose = drawChart($('chart'), bars, {period, mode: kind})
}

async function verify(r) {
  const box = $('evalPane')
  const periods = Number($('evalDays').value)
  const current = () => r === selected && pane === 'history' && periods === Number($('evalDays').value)
  box.innerHTML = '<div class="empty"><div class="spinner"></div>正在逐日重新训练模型…</div>'
  try {
    r.evaluation ||= {}
    r.evaluation[periods] ||= post('evaluate', {id: r.id, periods})
    const data = await r.evaluation[periods]
    if (!current()) return
    if (!data.count) {
      box.textContent = '样本不足，暂无可验证的交易日'
      return
    }
    const records = data.records.slice().reverse().map(rec => {
      const up = rec.score > .5, hit = up === Boolean(rec.actual)
      return `<tr><td>${rec.date}</td><td>${score(rec.score)}</td><td>${rec.actual ? '上涨' : '未涨'}</td><td>${hit ? '命中' : '未命中'}</td></tr>`
    })
    box.innerHTML = `<div class="metrics">${metric('方向准确率', percent(data.accuracy))}${metric('多数类基准', percent(data.baseline))}${metric('Brier 分数', data.brier.toFixed(4))}</div>
      <p>逐日重训 ${data.count} 次，原始评分高于 50 判涨。Brier 越低越好，历史频率基准为 ${data.brier_prior.toFixed(4)}。</p>
      <div class="records"><table><thead><tr><th>预测发出日</th><th>上涨评分</th><th>次日实际</th><th>结果</th></tr></thead><tbody>${records.join('')}</tbody></table></div>`
  } catch (e) {
    delete r.evaluation[periods]
    if (current()) box.textContent = e.message
  }
}

$('evalDays').onchange = () => verify(selected)

const points = value => (value > 0 ? '+' : '') + (100 * value).toFixed(2)
let rankRequest = 0

function rankingTable(data) {
  const group = `前 ${data.top_k} 名`
  const records = data.daily.slice().reverse().map(day => {
    const diff = day.top_rate - day.pool_rate
    return `<tr><td><button class="rankDay" data-date="${day.date}" aria-expanded="false" title="查看入选股票">
        ${icon('down')}<time>${day.date}<span> → ${day.next_date}</span></time></button></td>
      <td><b style="--rate:${percent(day.top_rate)}">${percent(day.top_rate)}</b></td>
      <td><b style="--rate:${percent(day.pool_rate)}">${percent(day.pool_rate)}</b></td>
      <td class="${tone(diff)}">${points(diff)}</td></tr>`
  })
  return `<div class="metrics">
      ${metric(group + '上涨率', percent(data.top_rate))}
      ${metric('全池上涨率', percent(data.pool_rate))}
      ${metric('差值（百分点）', points(data.lift))}
    </div>
    <p class="rankPeriod">预测日 ${data.start} 至 ${data.end} <span>· ${data.dates} 个可比交易日</span></p>
    <div class="records"><table><thead><tr><th>预测日 → 结果日</th><th>${group}</th><th>全池</th><th>差值</th></tr></thead>
    <tbody>${records.join('')}</tbody></table></div>`
}

function togglePicks(button, picks) {
  const row = button.closest('tr')
  if (button.getAttribute('aria-expanded') === 'true') {
    row.nextElementSibling.remove()
    button.setAttribute('aria-expanded', 'false')
    return
  }
  const details = picks.map(pick => {
    const weight = pick.weight < 1 ? `（同分占 ${percent(pick.weight)} 名额）` : ''
    return `<div><strong>${label(pick.symbol)} ${pick.symbol}</strong>
      <span>${score(pick.score)} 分${weight}</span>
      <em class="${pick.actual ? 'up' : ''}">${pick.actual ? '上涨' : '未涨'}</em></div>`
  })
  row.insertAdjacentHTML('afterend', `<tr class="rankPicks"><td colspan="4">${details.join('')}</td></tr>`)
  button.setAttribute('aria-expanded', 'true')
}

async function verifyRanking() {
  const request = ++rankRequest
  const box = $('rankResult')
  const top_k = Number($('topK').value), periods = Number($('rankDays').value)
  box.innerHTML = `<div class="empty"><div class="spinner"></div>正在逐日验证 ${rows.length} 只股票，首次计算需要一点时间…</div>`
  try {
    const data = await post('ranking', {ids: rows.map(r => r.id), top_k, periods})
    if (request !== rankRequest) return
    if (!data.dates) box.textContent = '缺少全池可比的交易日，请延长验证窗口或调整股票池'
    else {
      box.innerHTML = rankingTable(data)
      box.querySelector('tbody').onclick = event => {
        const button = event.target.closest('.rankDay')
        if (button) togglePicks(button, data.daily.find(day => day.date === button.dataset.date).picks)
      }
    }
  } catch (e) {
    if (request === rankRequest) box.textContent = e.message
  }
}

$('rankOpen').onclick = () => {
  const incomplete = issues.length || rows.some(r => r.stale)
  $('rankScope').textContent = `${mode === 'demo' ? '模拟数据' : '真实行情'} · 截至 ${cutoff} · ${rows.length} 只`
  $('rankControls').hidden = !!incomplete || rows.length < 2
  if ($('rankControls').hidden) {
    $('rankResult').textContent = incomplete ? '行情不完整，请刷新筛选或调整股票池后重试' : '排名验证至少需要 2 只股票'
  } else {
    const options = rows.slice(1).map((_, i) => new Option(`前 ${i + 1} 名`, i + 1))
    $('topK').replaceChildren(...options)
    $('topK').value = Math.min(3, rows.length - 1)
    verifyRanking()
  }
  $('rankDialog').showModal()
}
$('rankDialog').onclose = () => { rankRequest++ }
$('topK').onchange = $('rankDays').onchange = verifyRanking

function reportIssues() {
  const warnings = issues.map(e => [e.symbol, e.message].filter(Boolean).join(' '))
  warnings.push(...new Set(rows.flatMap(r => r.signals.issues)))
  for (const row of rows) {
    if (row.stale) warnings.push(row.symbol + ' 行情截至 ' + row.date + '，请核对停牌或数据延迟')
    if (row.basis === '后复权') warnings.push(row.symbol + ' 未复权行情无法对齐，已显示后复权价格')
  }
  $('issues').hidden = !warnings.length
  if (!warnings.length) return
  const details = document.createElement('details')
  const summary = document.createElement('summary')
  summary.textContent = `${warnings.length} 条行情提示，点击查看`
  details.open = !rows.length
  details.append(summary)
  for (const message of warnings) {
    const p = document.createElement('p')
    p.textContent = message
    details.append(p)
  }
  $('issues').replaceChildren(details)
}

async function scan(refresh = false) {
  if (loading || !$('end').reportValidity()) return
  loading = true
  pane = 'quotes'
  mode = $('mode').value
  cutoff = $('end').value
  $('demo').hidden = mode !== 'demo'
  $('mode').parentElement.classList.toggle('demo', mode === 'demo')
  const list = favorites ? [...stars] : pool
  issues = []
  rows = []
  $('issues').hidden = true
  const controls = ['mode', 'model', 'edit', 'run', 'end', 'all', 'favorites', 'rankOpen']
  controls.forEach(id => { $(id).disabled = true })
  $('runText').textContent = '筛选中…'
  $('status').textContent = '正在计算 ' + list.length + ' 只股票'
  renderRows()
  try {
    if (list.length) {
      const result = await post('screen', {symbols: list, end: cutoff, mode, refresh, model: $('model').value})
      rows = result.rows.map(r => ({...r, volumeRatio: r.signals.volume.ratio}))
      issues = result.errors
    }
  } catch (e) {
    issues.push({message: e.message})
  } finally {
    loading = false
    controls.forEach(id => { $(id).disabled = false })
    $('runText').textContent = '刷新筛选'
    $('status').textContent = `${mode === 'demo' ? '模拟数据' : '真实行情'} · 截至 ${cutoff} · 成功 ${rows.length}/${list.length} 只`
    const cached = rows.filter(row => row.cached).length
    if (cached) $('status').textContent += ` · 复用 ${cached} 只`
    reportIssues()
    renderRows()
  }
}

function star(symbol) {
  if (stars.has(symbol)) stars.delete(symbol)
  else if (stars.size < 20) stars.add(symbol)
  else {
    $('status').textContent = '最多收藏 20 只，请先移除部分自选股'
    return
  }
  save('stars', [...stars])
  if (favorites) {
    rows = rows.filter(r => stars.has(r.symbol))
    $('status').textContent = `截至 ${cutoff} · 自选 ${stars.size} 只`
  }
  renderRows()
}

function switchList(value) {
  if (!$('end').checkValidity()) $('end').value = cutoff
  favorites = value
  $('favorites').classList.toggle('current', value)
  $('all').classList.toggle('current', !value)
  $('title').textContent = value ? '我的自选股' : '选股工作台'
  $('edit').hidden = value
  $('min').value = '0'
  scan()
}

$('all').onclick = () => switchList(false)
$('favorites').onclick = () => switchList(true)
$('run').onclick = () => scan(true)
$('model').onchange = $('mode').onchange = () => {
  if (!$('end').checkValidity()) $('end').value = cutoff
  scan()
}
$('end').onchange = () => {
  if ($('end').value !== cutoff) $('status').textContent = '结果仍截至 ' + cutoff + '，点击刷新筛选以更新'
}
$('min').onchange = renderRows
$('star').onclick = () => star(selected.symbol)
$('rows').onclick = e => {
  const s = e.target.closest('tr')?.dataset.code
  if (!s) return
  if (e.target.closest('.star')) return star(s)
  selected = rows.find(r => r.symbol === s)
  renderRows()
  if (window.innerWidth <= 940) $('detail').scrollIntoView({block: 'start'})
}
document.querySelectorAll('[data-sort]').forEach(btn => {
  btn.onclick = () => {
    direction = sort === btn.dataset.sort ? -direction : -1
    sort = btn.dataset.sort
    renderRows()
  }
})
$('signalLine').onclick = () => $('factors').click()
$('factorPane').onclick = e => {
  const button = e.target.closest('.fundRow button')
  if (!button) return
  const target = $(button.getAttribute('aria-controls'))
  target.hidden = !target.hidden
  button.setAttribute('aria-expanded', !target.hidden)
}
for (const tab of ['quotes', 'factors', 'history']) $(tab).onclick = () => {
  pane = tab
  showDetail()
}
for (const group of ['periods', 'types']) $(group).onclick = event => {
  const target = event.target.closest('button')
  if (!target) return
  $(group).querySelector('.active').classList.remove('active')
  target.classList.add('active')
  if (group === 'periods') period = Number(target.dataset.days)
  else kind = target.dataset.kind
  showDetail()
}

$('help').onclick = $('detailHelp').onclick = () => $('guide').showModal()
document.querySelectorAll('[data-close]').forEach(btn => { btn.onclick = () => btn.closest('dialog').close() })
$('edit').onclick = () => {
  $('symbols').value = pool.join(', ')
  $('inputError').textContent = ''
  $('useStars').disabled = !stars.size
  $('poolDialog').showModal()
}
$('useStars').onclick = () => { $('symbols').value = [...stars].join(', ') }
$('restore').onclick = () => { $('symbols').value = defaults.join(', ') }
$('clear').onclick = () => { $('symbols').value = '' }
$('poolForm').onsubmit = e => {
  e.preventDefault()
  const entries = [...new Set($('symbols').value.split(/[\s,，;；、]+/).filter(Boolean))]
  if (!entries.length || entries.length > 20 || entries.some(s => !/^\d{6}$/.test(s))) {
    $('inputError').textContent = '请输入 1 至 20 个六位股票代码'
    return
  }
  const invalid = entries.filter(s => !validCode(s))
  if (invalid.length) {
    $('inputError').textContent = '不支持的 A 股代码 ' + invalid.join('、')
    return
  }
  if (!$('end').checkValidity()) $('end').value = cutoff
  pool = entries
  save('pool', pool)
  $('poolDialog').close()
  $('min').value = '0'
  scan()
}

$('download').onclick = () => {
  const visible = visibleRows()
  if (!visible.length) return
  const keys = ['股票代码', '简称', '行情日期', '收盘价', '涨跌幅', '上涨评分', '训练样本',
    '价格口径', '行情来源', '模型数据源', '可能延迟', '评分模型', ...factorHeaders(visible[0].signals)]
  const csv = [keys.join(','),
    ...visible.map(r => [r.symbol, names[r.symbol] || '', r.date, r.close.toFixed(2),
      change(r.change), score(r.score), r.samples, r.basis, r.source, r.model_source, r.stale ? '是' : '否',
      r.model, ...factorCells(r.signals)].join(','))]
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob(['\ufeff' + csv.join('\r\n')], {type: 'text/csv;charset=utf-8'}))
  a.download = `AKShare-${mode === 'demo' ? '离线演示' : '真实行情'}-${cutoff}.csv`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

if (location.search === '?demo') $('mode').value = 'demo'
scan()
