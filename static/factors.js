// 同日证据与导出共享单位。UI 不二次判断后端状态，避免显示舍入改变边界。
const fmt = (number, unit = '', digits = 2) => Number.isFinite(number) ? number.toFixed(digits) + unit : '—'
const signed = (value, unit) => Number.isFinite(value)
  ? (value > 0 ? '+' : '') + fmt(value * 100, unit) : '—'
const pct = value => signed(value, '%')
const delta = value => signed(value, ' pp')
const lots = n => Number.isFinite(n) ? fmt(n / 10000, ' 万手') : '—'
const tone = n => n > 0 ? 'up' : n < 0 ? 'down' : ''
const points = n => Number.isFinite(n) ? (n > 0 ? '+' : '') + n : '—'
export const ratioText = n => fmt(n, '×')

function fundRows(f) {
  return `<tr class="fundRow">
      <td><button type="button" aria-expanded="false" aria-controls="fund-${f.symbol}">
        <span>${f.name}<small>${f.symbol}</small></span></button></td>
      <td class="${tone(f.ret20)}">${pct(f.ret20)}</td>
      <td class="excess ${tone(f.excess20)}">${delta(f.excess20)}</td>
      <td>${ratioText(f.volume_ratio)}</td>
      <td><b class="${tone(f.score)}">${points(f.score)}</b> ${f.state}</td>
    </tr>
    <tr class="fundDetail" id="fund-${f.symbol}" hidden><td colspan="5">
      <span>偏离 20 日均线 <b>${pct(f.gap)}</b></span>
      <span>相对沪深 300 <b>${delta(f.excess20)}</b></span>
      <span>距 20 日收盘高点 <b>${pct(f.drawdown20)}</b></span>
      <span>${f.source || '行情缺失'}</span></td></tr>`
}

export function factorView(data, model) {
  const v = data.volume, m = data.market
  const balance = {偏牛: 'up', 偏熊: 'down'}[m.state] || ''
  const basis = {
    legacy: '原模型保留 v3.1 的 13 项价量特征。大盘与 ETF 仅供对照。',
    price: '8 项价格与波动因子。量能、大盘与 ETF 仅供对照。',
    volume: '11 项因子，包含价格与相对量能。大盘与 ETF 仅供对照。',
    market: '15 项因子，包含量价与沪深 300 趋势。ETF 仅供对照。',
    full: '20 项因子，包含量价、大盘、四只 ETF 评分与大小盘收益差。'
  }[model.split('@')[0]]
  const blend = model.endsWith('@35') ? '评分由 35% 模型输出和 65% 历史上涨频率组成。' : ''
  return `<div class="signalSummary">
      <section><h3>个股量比 <strong>${ratioText(v.ratio)}</strong><em>${v.state}${v.direction}</em></h3>
        <p>当日 ${lots(v.current)}　前 20 日均量 ${lots(v.previous_mean)}</p>
        <p>个股 20 日相对大盘 <b>${delta(m.relative20)}</b></p>
      </section>
      <section><h3>沪深300 <strong class="${balance}">${m.state}</strong><em>${pct(m.ret20)} / 20 日</em></h3>
        <p>收盘 ${fmt(m.close)}　${m.source || '行情缺失'}</p>
        <p>MA20 ${fmt(m.ma20)}　MA60 ${fmt(m.ma60)}</p>
      </section>
    </div>
    <div class="fundTitle"><h3>宽基 ETF</h3><small>点击基金名查看依据　pp 为百分点</small></div>
    <table class="funds" aria-label="四只宽基 ETF 评价">
      <thead><tr><th>基金</th><th>20 日涨跌</th><th class="excess">相对大盘</th><th>量比</th><th>强弱评分</th></tr></thead>
      <tbody>${data.etfs.map(fundRows).join('')}</tbody>
    </table>
    <div class="factorNote"><p>${basis}${blend}</p>
      <details><summary>量能、牛熊与 ETF 评分标准</summary>
        <p>量比为当日成交量除以前 20 日均量。达到 1.5 倍为放量，不超过 0.7 倍为缩量。量价方向使用后复权涨跌。</p>
        <p>沪深 300 收盘高于 60 日均线，20 日均线高于 60 日均线，20 日收益为正，三者同时满足为偏牛，全部反向为偏熊，其余为震荡。</p>
        <p>ETF 的 20 日均线偏离、20 日收益与同期超额分别超过 1%、2% 和 1 个百分点各得 1 分，低于对应负值各扣 1 分。合计达到 2 分为偏强，低至 −2 分为偏弱，其余为中性。数据不足时显示未知。基金采用后复权，基准为沪深 300 价格指数。</p>
      </details>
    </div>`
}

export function factorHeaders(data) {
  return ['20日量比', '量能状态', '后复权方向', '当日成交量(手)', '前20日均量(手)', '大盘状态',
    '沪深300收盘', '大盘MA20', '大盘MA60', '大盘20日涨跌', '个股相对大盘20日差值(pp)',
    ...data.etfs.flatMap(f => ['状态', '评分', '量比', '20日涨跌', '偏离20日均线', '相对大盘(pp)', '距20日高点']
      .map(s => f.symbol + s))]
}

export function factorCells(data) {
  const v = data.volume, m = data.market
  const pp = value => Number.isFinite(value) ? fmt(value * 100) : ''
  return [v.ratio, v.state, v.direction, v.current, v.previous_mean, m.state,
    m.close, m.ma20, m.ma60, pct(m.ret20), pp(m.relative20),
    ...data.etfs.flatMap(f => [f.state, f.score, f.volume_ratio, pct(f.ret20), pct(f.gap),
      pp(f.excess20), pct(f.drawdown20)])].map(v => v === '—' ? '' : v ?? '')
}
