'use strict'
const $ = id => document.getElementById(id)
const research = JSON.parse($('snapshot').textContent)
const {results, history: sessions, curves, styles, structure, world} = research
const labels = {legacy:'原模型', 'market@35':'量价与大盘收缩', 'full@35':'全因子收缩', index:'沪深 300'}
const palette = {legacy:'#af6b13','market@35':'#1d5be3','full@35':'#008576',index:'#707993'}
const models = ['market@35','full@35','legacy']
const series = [...models,'index']
const fmt = (v,n=2) => v == null ? '—' : v.toFixed(n)
const pct = (v,n=2) => v == null ? '—' : fmt(v*100,n)+'%'
const yuan = v => v === 0 ? '0 元' : fmt(v/10000)+' 万元'
const gain = v => `<b class="${v>0?'rise':v<0?'fall':''}">${pct(v)}</b>`
const tag = k => `<span class="name"><i style="--dot:${palette[k]}"></i>${labels[k]}</span>`
const cells = (items,head=false) => '<tr>'+items.map((v,i) => head||!i?
  `<th scope="${head?'col':'row'}">${v}</th>`:`<td>${v}</td>`).join('')+'</tr>'
const table = (id,names,rows) => {
  $(id).innerHTML=`<thead>${cells(names,true)}</thead><tbody>${rows.map(row=>cells(row)).join('')}</tbody>`
}
const options = (id,map,value) => {
  for (const [k,v] of Object.entries(map)) $(id).add(new Option(v,k))
  $(id).value=value
}
let stage, scenario, info, paths, offset, view, posX, posY

function setStage() {
  stage=$('stage').value
  scenario=$('scenario').value
  info=results.stages[stage]
  offset=sessions.findIndex(r=>r.date===info.first)
  const cap=curves[stage].index.length
  if (!paths || paths.index.length!==cap+1) {
    $('cursor').max=cap-1
    $('cursor').value=cap-1
  }
  const stats = k => info.models[k][scenario]
  paths = {index:[1,...curves[stage].index]}
  for (const k of models) paths[k]=[1,...curves[stage][k][scenario].map(x=>x/stats(k).initial)]
  const body=series.map(k=>{
    const s=k==='index'?info.benchmark:stats(k)
    return cells([tag(k),gain(s.net_return),pct(s.trade_win),pct(s.day_win),pct(s.max_drawdown),
      s.trades??'—',k==='index'?'—':yuan(s.fees+s.slippage)])
  })
  $('performance').tBodies[0].innerHTML=body.join('')
  const best=models.reduce((a,b)=>stats(a).net_return>=stats(b).net_return?a:b)
  const margin=(stats(best).net_return-info.benchmark.net_return)*100
  const plain=models.every(k=>results.choices[k]===scenario)
  $('summary').innerHTML=`<b>${plain?'锁定方案':'对照情景'}</b>${info.first} 至 ${info.last} 共 ${cap} 天。${labels[best]}在三者中收益最高，${margin>=0?'高于':'低于'}沪深 300 约 ${fmt(Math.abs(margin))} 个百分点。`
  table('costs',['账户','佣金','过户费','印花税','滑点','买入未成','卖出顺延','期末批次','收盘仓位均值'],models.map(k=>{
    const s=stats(k)
    return [labels[k],...[s.commission,s.transfer,s.stamp,s.slippage].map(x=>fmt(x)+' 元'),
      s.buy_rejected,s.sell_deferred,s.open_count,pct(s.avg_exposure)]
  }))
  draw()
}

function draw(){
  const width=$('curve').clientWidth
  if(!width || !paths) return
  const height=$('curve').clientHeight
  const dd=$('metric').value==='drawdown'
  let min=0,max=0
  view={}
  for (const k of series){
    let peak=1
    view[k]=paths[k].map(v=>{
      peak=Math.max(peak,v)
      return dd?v/peak-1:v-1
    })
    min=Math.min(min,...view[k])
    max=Math.max(max,...view[k])
  }
  const step=[.01,.02,.025,.05,.1,.15,.2,.25,.3,.4,.5,1].find(t=>t>=(max-min)/6)||1
  min=Math.floor(min/step)*step
  max=Math.ceil(max/step)*step
  if(min===max) max+=step
  const left=46,right=width-15,bottom=height-28
  posX=i=>left+(right-left)*i/(view.index.length-1)
  posY=y=>12+(bottom-12)*(max-y)/(max-min)
  let svg=''
  for(let y=min; y<=max+1e-8; y+=step) {
    const mid=Math.abs(y)<1e-8
    svg+=`<line x1="${left}" x2="${right}" y1="${posY(y)}" y2="${posY(y)}" stroke="${mid?'#a3b6d3':'#e7edf5'}"/>
      <text x="${left-9}" y="${posY(y)+4}" text-anchor="end">${mid?'0%':pct(y,step===.025?1:0)}</text>`
  }
  const count=width>860?7:width>540?4:2
  for(let i=0;i<=count;i++){
    const t=Math.round((view.index.length-1)*i/count)
    svg+=`<text x="${posX(t)}" y="${height-4}" text-anchor="${i===0?'start':i===count?'end':'middle'}">${sessions[offset+t-1].date.slice(0,7)}</text>`
  }
  for (const k of ['index','legacy','full@35','market@35']){
    const d=view[k].map((v,i)=>(i?'L':'M')+posX(i).toFixed(2)+','+posY(v).toFixed(2)).join(' ')
    svg+=`<path data-series="${k}" fill="none" stroke="${palette[k]}" stroke-width="${k==='market@35'?2.35:1.65}" stroke-linejoin="round" ${k==='index'?'stroke-dasharray="5 3"':''} d="${d}"/>`
  }
  $('curve').innerHTML=svg+'<g id="pointer"></g>'
  inspect()
}

function inspect(){
  const i=Number($('cursor').value)
  const day=sessions[i+offset], prev=sessions[i+offset-1]
  $('prevDay').disabled=i===0
  $('nextDay').disabled=i===Number($('cursor').max)
  $('currentDate').textContent=day.date
  $('signalDay').textContent=prev.date+' 收盘选出'
  $('legend').innerHTML=series.map(k=>`<span>${tag(k)} <strong>${pct(view[k][i+1])}</strong></span>`).join('')
  const x=posX(i+1)
  $('pointer').innerHTML=`<line x1="${x}" x2="${x}" y1="8" y2="${$('curve').clientHeight-25}" stroke="#98a8bd" stroke-dasharray="2 3"/>`+
    series.map(k=>`<circle cx="${x}" cy="${posY(view[k][i+1])}" r="3.75" fill="${palette[k]}" stroke="white"/>`).join('')
  $('recommendations').innerHTML=models.map(k=>`<div>${tag(k)}<span class="codes">${prev.picks[k].join('　')}</span>${gain(paths[k][i+1]/paths[k][i]-1)}</div>`).join('')
  $('closeInfo').innerHTML=`<b>${day.state}</b> · ${day.style}<br>60 日线上占 ${pct(day.width,1)}　量能 ${fmt(day.amount_ratio)} 倍<br>${day.chan}　波浪${day.elliott}`
  const paused=scenario==='cautious' && prev.state==='偏熊'
  $('plan').textContent=(paused?'前日偏熊，这一天暂停新买。':'前三名为候选，未成交不替补。')+'右列为账户当日涨跌，含前期持仓。收盘判断供下一交易日参考。'
}

$('stage').onchange=$('scenario').onchange=setStage
$('metric').onchange=draw
$('cursor').oninput=inspect
$('prevDay').onclick=()=>{$('cursor').stepDown();inspect()}
$('nextDay').onclick=()=>{$('cursor').stepUp();inspect()}
$('curve').onclick=e=>{
  const left=$('curve').getBoundingClientRect().left+posX(0)
  $('cursor').value=Math.round((e.clientX-left)/(posX(1)-posX(0)))-1
  inspect()
}
window.addEventListener('resize',draw)
setStage()

const latest=sessions.at(-1)
const readings=[
  ['大盘判断',latest.state,`${latest.bear} 项偏熊 · ${latest.bull} 项偏牛`],
  ['样本广度',pct(latest.width,1),'收盘站上 60 日均线'],
  ['全市场量能',latest.persistent,`5 日 / 前 60 日为 ${fmt(latest.amount_5_60)} 倍`],
  ['科技趋势',latest.tech_count+' / 3','处于强趋势的 ETF 数'],
  ['连板环境',latest.board,'连板占涨停 '+pct(latest.concentration,1)]
]
$('readings').innerHTML=readings.map(([k,v,h])=>`<div>${k}<strong>${v}</strong><small>${h}</small></div>`).join('')
const months=Object.fromEntries(Object.keys(styles.months).reverse().map(k=>[k,k]))
options('monthA',months,'2026-06')
options('monthB',months,'2026-12')
const rate=(d,post='')=>`${pct(d['continuation'+post],2)} <small>${d['high'+post+'_hit']}/${d['high'+post+'_n']}</small>`
function compare(){
  const keys=[$('monthA').value,$('monthB').value]
  const metrics=[
    ['交易日',d=>d.days],['日均成交额',d=>fmt(d.amount/10000)+' 万亿'],
    ['科技等权收益',d=>gain(d.tech_return)],['沪深 300 收益',d=>gain(d.index_return)],
    ['科技强势日',d=>d.strong],['接力活跃日',d=>d.active],
    ['日均连板家数',d=>fmt(d.lianban)],['连板占涨停',d=>pct(d.concentration)],
    ['三板以上晋级',d=>rate(d)],['五板以上晋级',d=>rate(d,'5')]
  ]
  const rows=metrics.map(([k,f])=>[k,...keys.map(day=>f(styles.months[day]))])
  for(const [post,n] of [['',3],['5',5]]) {
    rows.push(['剔除冲突日 ≥'+n+' 板',...keys.map(day=>rate(styles.strict.months[day],post))])
  }
  table('compare',['统计项',...keys],rows)
}
$('monthA').onchange=$('monthB').onchange=compare
compare()

function conditions(){
  const k=$('volumeWindow').value
  const names=['缩量','正常','放量']
  const rows=[
    ['有效天数',d=>d.days],['连板家数',d=>fmt(d.lianban)],['最高板均值',d=>fmt(d.max_board)],
    ['连板占涨停',d=>pct(d.concentration)],['次日晋级 ≥3 板',d=>pct(d.continuation)],['观察次数',d=>d.high_n],
    ['次日晋级 ≥5 板',d=>pct(d.continuation5)],['观察次数',d=>d.high5_n],
    ['后 20 日科技收益',d=>pct(d.tech_next20)],['已知窗口',d=>d.tech_n]
  ]
  table('conditions',['日均或比率',...names],rows.map(([title,f])=>[title,...names.map(s=>f(styles[k][s]))]))
  const difference=series=>{
    const delta=series.delta[k].continuation5
    return delta?`差 ${fmt(delta[0]*100)} 个百分点，95% 区间 [${fmt(delta[1]*100)}, ${fmt(delta[2]*100)}]。`:'可比较样本不足。'
  }
  $('difference').textContent=`五板及以上晋级率，缩量相对正常${difference(styles)}剔除 ${styles.strict.screened} 个最高板或家数有冲突的交易日后，${difference(styles.strict)}`
}
$('volumeWindow').onchange=conditions
conditions()

const markets={HSI:'恒生指数',KOSPI:'韩国综合',NKY:'日经 225',SPX:'标普 500',IXIC:'纳斯达克综合',SMI:'瑞士 SMI'}
function international(){
  const h=$('horizon').value
  const bar=v=>v==null?'—':`<span class="bar" style="--size:${Math.abs(100*v)}%;--color:${v>0?'#d9e7ff':'#ffe6cb'}">${fmt(v,3)}</span>`
  const rows=Object.keys(markets).filter(k=>world.correlation[k]).map(k=>{
    const {same,known}=world.correlation[k]
    const a=same[h],b=known[h]
    return [markets[k],a.n,bar(a.pearson),fmt(a.spearman,3),b.n,bar(b.pearson),fmt(b.spearman,3),pct(b.same_sign,1),b.last]
  })
  table('international',['对照指数','同期样本','同期 Pearson','同期秩相关','开盘前样本','开盘前 Pearson','开盘前秩相关','开盘前同向','配对至'],rows)
}
$('horizon').onchange=international
international()

const funds={'000300':'沪深 300 指数','510050':'上证 50 ETF','510300':'沪深 300 ETF','510500':'中证 500 ETF','512100':'中证 1000 ETF','515000':'科技 ETF','512480':'半导体 ETF','588000':'科创 50 ETF'}
options('instrument',funds,'000300')
function patterns(){
  const s=structure[$('instrument').value]
  const p=s.latest
  const range=p.low_center==null?'':` · ${p.low_center} 至 ${p.high_center}`
  const evidence=s.chan[p.chan]
  $('patternInfo').innerHTML=`<div class="summary">${p.chan}${range}</div><b>波浪 · ${p.elliott}</b><p>历史上同类中枢位置有 ${evidence.n20} 个已走完 20 日的窗口，平均收益 ${pct(evidence.avg20)}。窗口重叠，不能当成独立交易。</p>`
  const items=p.path.split('|').reverse().map((entry,i)=>{
    const [date,known,value]=entry.split('/')
    return [i%2===0?p.direction:p.direction==='顶'?'底':'顶',date,known,value]
  })
  table('turns',['端点','发生日','确认日','位置'],items)
}
$('instrument').onchange=patterns
patterns()
const w=world.wave
$('cycle').innerHTML=`<div class="summary">${w.phase}</div><p>档案版本 ${w.version}，按 ${w.available_from} 起可用，覆盖 ${w.first_year}–${w.latest_year} 年。</p><div class="scroll"><table id="worldStats"></table></div>`
table('worldStats',['年率','10 年均值','30 年均值','差值 / 百分点'],[['实际增长','gdp'],['平减指数通胀','deflator']].map(([name,k])=>[name,fmt(w[k+'_ma10'])+'%',fmt(w[k+'_ma30'])+'%',fmt(w[k+'_10m30'])]))

function grouped(){
  const key=$('styleGroup').value
  const current={state:latest.state,style:latest.style,board:latest.board,trend:latest.tech_count>=2?'强':'弱',
    macro_liquidity:latest.state+'·'+latest.persistent}[key]
  const data=Object.entries(styles[key]).sort((a,b)=>b[1].days-a[1].days)
  const rows=data.map(([name,s])=>[
    name+(s.days<30?' <small>小样本</small>':''),s.days,rate(s),rate(s,'5'),
    s.tech_n,gain(s.tech_next20),gain(s.excess_next20),pct(s.tech_beat)
  ])
  table('styleTable',['收盘环境','天数','≥3 板晋级','≥5 板晋级','20 日窗口','科技收益','相对沪深 300','跑赢占比'],rows)
  const match=data.findIndex(([name])=>name===current)
  if(match>=0) $('styleTable').tBodies[0].rows[match].className='highlight'
}
$('styleGroup').onchange=grouped
grouped()
