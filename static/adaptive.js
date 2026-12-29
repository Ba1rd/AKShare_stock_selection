const byId = id => document.getElementById(id)

for (const button of document.querySelectorAll(".board-title button")) {
  const table = byId(button.getAttribute("aria-controls"))
  const more = table.querySelectorAll("tbody tr:nth-child(n+6)")
  const label = button.textContent
  button.addEventListener("click", () => {
    const expanded = button.getAttribute("aria-expanded") === "true"
    for (const row of more) row.hidden = expanded
    button.textContent = expanded ? label : "仅看前五名"
    button.setAttribute("aria-expanded", !expanded)
  })
}

for (const group of document.querySelectorAll(".switch")) {
  const buttons = group.querySelectorAll("button")
  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const item of buttons) {
        item.setAttribute("aria-pressed", item === button)
        byId(item.getAttribute("aria-controls")).hidden = item !== button
      }
    })
  }
}

function drawHistory(points) {
  const container = byId("curve")
  const svg = container.querySelector("svg")
  const marker = document.createElementNS(svg.namespaceURI, "g")
  const last = points.length - 1
  const left = 40
  const values = points.flatMap(p => [p.nav, p.benchmark])
  const low = Math.floor(Math.min(1, ...values) * 20) / 20
  const high = Math.max(low + .05, Math.ceil(Math.max(1, ...values) * 20) / 20)
  const colors = { benchmark: "#ad7223", nav: "#1c57ce" }
  let width, bottom, selected = last
  const x = index => left + index / Math.max(1, last) * width
  const y = value => 12 + (high - value) / (high - low) * (bottom - 12)

  function add(parent, tag, attributes, text) {
    const node = document.createElementNS(svg.namespaceURI, tag)
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value)
    if (text) node.textContent = text
    parent.append(node)
  }

  function select(index) {
    selected = Math.min(last, Math.max(0, index))
    const point = points[selected]
    byId("day").textContent = point.date
    for (const key of ["nav", "benchmark", "exposure", "target", "bull", "short"]) {
      const value = point[key]
      byId(key).textContent = !Number.isFinite(value) ? "—"
        : key === "nav" || key === "benchmark" ? value.toFixed(4)
        : key === "exposure" || key === "target" ? (value * 100).toFixed(1) + "%"
        : value.toFixed(1)
    }
    container.setAttribute("aria-valuenow", selected)
    container.setAttribute("aria-valuetext", byId("point").innerText)
    marker.replaceChildren()
    const cx = x(selected)
    add(marker, "line", {x1: cx, x2: cx, y1: 12, y2: bottom, stroke: "#7287a5", "stroke-dasharray": "4 3"})
    for (const [key, fill] of Object.entries(colors)) {
      add(marker, "circle", {cx, cy: y(point[key]), r: 4, fill, stroke: "white", "stroke-width": 1.5})
    }
  }

  function render() {
    width = svg.clientWidth - left - 8
    bottom = svg.clientHeight - 26
    svg.replaceChildren()
    for (let i = 0; i <= 4; i++) {
      const value = low + i * (high - low) / 4
      const row = y(value)
      add(svg, "line", {x1: left, x2: left + width, y1: row, y2: row, stroke: "#dce5ef"})
      add(svg, "text", {x: left - 7, y: row + 4, "text-anchor": "end"}, value.toFixed(2))
    }
    const ticks = Math.min(last, Math.max(1, Math.floor(width / 105)))
    for (let i = 0; i <= ticks; i++) {
      const k = Math.round(i * last / Math.max(1, ticks))
      add(svg, "text", {x: x(k), y: bottom + 20, "text-anchor": !i ? "start" : i === ticks ? "end" : "middle"},
          points[k].date.slice(0, 7))
    }
    for (const [key, stroke] of Object.entries(colors)) {
      const coords = points.map((p, i) => x(i).toFixed(2) + "," + y(p[key]).toFixed(2)).join(" ")
      add(svg, "polyline", {points: coords, stroke, fill: "none", "stroke-width": key === "nav" ? 2 : 1.5})
    }
    svg.append(marker)
    select(selected)
  }

  const pick = event => select(Math.round((event.clientX - svg.getBoundingClientRect().left - left) / width * last))
  container.addEventListener("click", pick)
  container.addEventListener("pointermove", e => { if (e.buttons === 1) pick(e) })
  container.addEventListener("keydown", e => {
    const index = {ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: last}[e.key]
    if (index === undefined) return
    e.preventDefault()
    select(index)
  })
  container.setAttribute("aria-valuemax", last)
  new ResizeObserver(render).observe(container)
}

const {curve} = JSON.parse(byId("data").textContent)
if (curve.length) drawHistory(curve)
