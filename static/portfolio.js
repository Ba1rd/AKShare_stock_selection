const byId = id => document.getElementById(id)
const pct = value => (value * 100).toFixed(2) + "%"
const color = value => value > 0 ? "up" : value < 0 ? "down" : ""
const change = value => (value > 0 ? "+" : "") + pct(value)
const archive = byId("archive")

function setExpanded(button, open) {
  const body = byId(button.getAttribute("aria-controls"))
  button.setAttribute("aria-expanded", open)
  button.hidden = body.rows.length <= 5
  button.textContent = open ? "仅看前五" : "展开全部 " + body.rows.length
  for (const row of body.rows) row.hidden = !open && row.sectionRowIndex >= 5
}

for (const button of document.querySelectorAll(".expand")) {
  button.onclick = () => setExpanded(button, button.getAttribute("aria-expanded") !== "true")
}
for (const button of document.querySelectorAll(".tabs button")) {
  button.onclick = () => {
    for (const item of button.parentElement.children) {
      item.setAttribute("aria-pressed", item === button)
      byId(item.getAttribute("aria-controls")).hidden = item !== button
    }
  }
}

function table(id, rows, empty) {
  const body = byId(id)
  const fragment = document.createDocumentFragment()
  for (const values of rows) {
    const row = document.createElement("tr")
    for (const [text, tone, code] of values) {
      const cell = row.insertCell()
      cell.textContent = text
      if (tone) cell.className = tone
      if (code) {
        const small = document.createElement("small")
        small.textContent = " " + code
        cell.append(small)
      }
    }
    fragment.append(row)
  }
  if (!rows.length) {
    const cell = fragment.appendChild(document.createElement("tr")).insertCell()
    cell.colSpan = body.closest("table").tHead.rows[0].cells.length
    cell.textContent = empty
  }
  body.replaceChildren(fragment)
  const button = document.querySelector('button[aria-controls="' + id + '"]')
  setExpanded(button, button.getAttribute("aria-expanded") === "true")
}

function quotes(snapshot) {
  const stamp = byId("price-time")
  if (!stamp) return
  stamp.textContent = snapshot ? "报价取自 " + snapshot.as_of + "。" : "当前无有效报价。"
  for (const cell of document.querySelectorAll("[data-code]")) {
    const quote = snapshot?.quotes[cell.dataset.code]
    cell.textContent = quote ? quote.last.toFixed(2) : "—"
    cell.className = quote ? color(quote.r1) : ""
  }
}

function state(text, warning) {
  byId("status").textContent = text
  byId("live").classList.toggle("warning", warning)
}

function show(view) {
  if (!view?.ok || !view.as_of || !view.source || typeof view.stale !== "boolean"
      || !view.count || !view.index || !view.quotes || !Array.isArray(view.sectors) || !Array.isArray(view.leaders)) {
    throw Error("行情不完整")
  }
  const sectors = view.sectors.map(s => [
    [s.name], [s.count], [change(s.r1), color(s.r1)], [pct(s.breadth)], [s.leader]
  ])
  const leaders = view.leaders.map(s => [
    [s.name, "", s.code], [s.last.toFixed(2)], [change(s.r1), color(s.r1)], [s.industry]
  ])
  const last = view.index.last.toFixed(2)
  byId("last").textContent = last
  byId("move").textContent = change(view.index.r1)
  byId("move").className = color(view.index.r1)
  const counts = [view.up, view.flat, view.down]
  counts.forEach((n, i) => {
    byId("counts").children[i].textContent = ["上涨 ", "平盘 ", "下跌 "][i] + n
    byId("breadth").children[i].style.width = pct(n / view.count)
  })
  byId("coverage").textContent = view.source + "　覆盖 " + view.count + " / " + view.universe + " 只"
  byId("stamp").textContent = "上海时间 " + view.as_of
  byId("message").textContent = view.message
  table("sectors", sectors, "暂无足够的行业样本")
  table("leaders", leaders, "暂未观察到涨停股")
  const prefix = archive ? "快照时段 " : ""
  state(prefix + view.session + (view.stale ? "　行情过期" : "") + (archive ? "　离线不刷新" : ""), view.stale)
  quotes(view.stale ? null : view)
  byId("quote-box").hidden = false
}

function subscribe() {
  const refresh = byId("refresh")
  let timer, current
  async function update() {
    if (document.hidden || current) return
    clearTimeout(timer)
    const request = current = new AbortController()
    const timeout = setTimeout(() => request.abort(), 30000)
    refresh.disabled = true
    refresh.textContent = "正在刷新"
    let seconds = 30
    try {
      const response = await fetch("/api/live", {cache: "no-store", signal: request.signal})
      const view = await response.json()
      if (request !== current) return
      if (Number.isInteger(view.refresh_seconds)) seconds = Math.min(300, Math.max(5, view.refresh_seconds))
      if (!response.ok) throw Error("行情不可用")
      show(view)
    } catch {
      if (request !== current) return
      quotes(null)
      const cached = !byId("quote-box").hidden
      state(cached ? "刷新失败　下方为过期快照" : "刷新失败　暂无有效行情", true)
      byId("message").textContent = ""
    } finally {
      clearTimeout(timeout)
      if (request === current) {
        refresh.disabled = false
        refresh.textContent = "刷新行情"
        current = null
        const next = new Date(Date.now() + seconds * 1000)
        byId("schedule").textContent = "下次自动刷新 " + next.toLocaleTimeString("zh-CN", {
          timeZone: "Asia/Shanghai", hour12: false
        })
        timer = setTimeout(update, seconds * 1000)
      }
    }
  }
  refresh.onclick = update
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(timer)
      current?.abort()
      current = null
      quotes(null)
      state("后台暂停　恢复后重新获取", true)
    } else update()
  })
  update()
}

if (!archive) subscribe()
else if (byId("live")) {
  try { show(JSON.parse(archive.textContent)) }
  catch { state("离线包未包含有效行情", true) }
}

function historyChart(points) {
  const container = byId("curve")
  const svg = container.querySelector("svg")
  const marker = document.createElementNS(svg.namespaceURI, "g")
  const last = points.length - 1
  const detailed = "v8" in points[0]
  const keys = detailed ? ["benchmark", "v8", "fixed", "nav"] : ["benchmark", "fixed", "nav"]
  const sleeves = detailed ? ["core", "trend", "short", "etf"] : ["core", "satellite"]
  const values = points.flatMap(p => keys.map(key => p[key]))
  const floor = Math.floor(Math.min(1, ...values) * 20) / 20
  const ceiling = Math.max(floor + .05, Math.ceil(Math.max(1, ...values) * 20) / 20)
  const peaks = {}
  const declines = detailed && points.map(p => {
    const row = {}
    for (const key of keys) {
      peaks[key] = Math.max(peaks[key] || 1, p[key])
      row[key] = key === "nav" ? p.drawdown : 1 - p[key] / peaks[key]
    }
    return row
  })
  let drawdown = false, lo = floor, hi = ceiling
  const metric = (i, key) => (drawdown ? declines : points)[i][key]
  const weight = (p, count) => sleeves.slice(0, count).reduce((sum, key) => sum + p[key], 0)
  const left = 40
  let width, base, selected = last
  const x = i => left + i / Math.max(1, last) * width
  const y = value => 10 + (hi - value) / (hi - lo) * (base - 10)

  function element(parent, tag, attributes, text) {
    const node = document.createElementNS(svg.namespaceURI, tag)
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value)
    if (text) node.textContent = text
    parent.append(node)
  }

  function select(index) {
    selected = Math.max(0, Math.min(last, index))
    const p = points[selected]
    byId("day").textContent = p.date
    for (const key of keys) byId(key).textContent = drawdown ? pct(metric(selected, key)) : p[key].toFixed(4)
    for (const key of sleeves) byId(key).textContent = pct(p[key])
    if (detailed) byId("cash").textContent = pct(Math.max(0, 1 - weight(p, sleeves.length)))
    container.setAttribute("aria-valuenow", selected)
    const labels = [...byId("point").querySelectorAll(".key")].map(el => el.textContent)
    container.setAttribute("aria-valuetext", [p.date, drawdown ? "回撤" : "净值", ...labels].join(" "))
    marker.replaceChildren()
    const cx = x(selected)
    element(marker, "line", {x1:cx, x2:cx, y1:10, y2:base+80, stroke:"#526680", "stroke-dasharray":"3 3"})
    for (const key of keys) {
      element(marker, "circle", {cx, cy:y(metric(selected, key)), r:4, fill:"var(--"+key+")", stroke:"white"})
    }
  }

  function render() {
    width = svg.clientWidth - left - 6
    base = svg.clientHeight - 106
    svg.replaceChildren()
    const label = (text, row) => element(svg, "text", {x:left-6, y:row+4, "text-anchor":"end"}, text)
    for (let i = 0; i <= 4; i++) {
      const v = lo + i * (hi - lo) / 4
      element(svg, "line", {x1:left, x2:left+width, y1:y(v), y2:y(v), stroke:"#d9e3f2"})
      label(drawdown ? (v * 100).toFixed(0) + "%" : v.toFixed(2), y(v))
    }
    const ticks = Math.min(last, Math.max(1, Math.floor(width / 100)))
    for (let i = 0; i <= ticks; i++) {
      const k = Math.round(i * last / Math.max(1, ticks))
      element(svg, "text", {x:x(k), y:base+100, "text-anchor":!i?"start":i===ticks?"end":"middle"},
              points[k].date.slice(0, 7))
    }
    const line = fn => points.map((p,i) => x(i).toFixed(1) + "," + fn(p,i).toFixed(1)).join(" ")
    for (const key of keys) {
      element(svg, "polyline", {points:line((p,i) => y(metric(i,key))), stroke:"var(--"+key+")",
        "stroke-width":key === "nav" ? 2.2 : 1.5, fill:"none"})
    }
    const bottom = base + 80
    label("100%", bottom - 60)
    label("0%", bottom)
    element(svg, "rect", {x:left, y:bottom-60, width, height:60, fill:"var(--cash, #e5ecf4)"})
    for (let i = sleeves.length - 1; i >= 0; i--) {
      const key = sleeves[i]
      const trace = line(p => bottom - 60 * weight(p, i + 1))
      element(svg, "polygon", {points:left + "," + bottom + " " + trace + " " + x(last) + "," + bottom,
        fill:"var(--" + key + ")"})
    }
    svg.append(marker)
    select(selected)
  }

  for (const button of document.querySelectorAll("[data-plot]")) {
    button.onclick = () => {
      for (const item of button.parentElement.children) item.setAttribute("aria-pressed", item === button)
      drawdown = button.dataset.plot === "drawdown"
      // Put the worst loss at the bottom and the high-water mark at the top.
      lo = drawdown ? Math.max(1, Math.ceil(25 * Math.max(...declines.flatMap(Object.values)))) / 25 : floor
      hi = drawdown ? 0 : ceiling
      render()
    }
  }
  const pick = e => select(Math.round((e.clientX - svg.getBoundingClientRect().left - left) / width * last))
  container.addEventListener("click", pick)
  container.addEventListener("pointermove", e => { if (e.buttons === 1) pick(e) })
  container.addEventListener("keydown", e => {
    const index = {ArrowLeft:selected-1, ArrowRight:selected+1, Home:0, End:last}[e.key]
    if (index === undefined) return
    e.preventDefault()
    select(index)
  })
  container.setAttribute("aria-valuemax", last)
  new ResizeObserver(render).observe(container)
}

const data = JSON.parse(byId("data").textContent)
if (data) historyChart(data.curve)
