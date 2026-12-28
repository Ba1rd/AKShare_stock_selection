'use strict'
;(() => {
  const $ = id => document.getElementById(id)
  const data = JSON.parse($('data').textContent)
  const market = data.market
  const dates = market.map(r=>r.date)
  const names = {
    standard:"动态 · 标准",defensive:"动态 · 保守",aggressive:"动态 · 积极",
    quant:"多维 · 因子组合",quant_xgb:"多维 · 净收益回归",no_volume:"多维 · 固定量能系数",
    fixed_xgb:"回归 · 固定量能系数",blind_xgb:"回归 · 屏蔽大盘量能",
    net2:"短线接力 2 日",net3:"短线接力 3 日",net20:"趋势 20 日",net60:"趋势 60 日",all2:"全池净收益 2 日",
    legacy:"v5 原模型","market@35":"v5 量价与大盘收缩","full@35":"v5 全因子收缩",
    matched:"v5 量价排序 · 锁定仓期",matched_quant:"v5 量价排序 · 多维仓期",
    ic2:"因子接力 2 日",ic3:"因子接力 3 日",ic20:"因子趋势 20 日",ic60:"因子趋势 60 日"
  }
  const factors = {
    r1:'单日涨跌',r5:'5 日收益',r20:'20 日收益',r60:'60 日收益',mom60_5:'跳过近 5 日动量',
    ma5:'偏离 5 日均线',ma20:'偏离 20 日均线',ma60:'偏离 60 日均线',slope:'均线斜率',rel20:'相对强弱',
    overnight:'隔夜收益',intraday:'日内收益',range:'振幅',strength:'收盘位置',from_high:'离高幅度',vol20:'波动率',
    downside:'下行波动',vol_ratio:'单日量比',activity:'近期量比',illiquidity:'流动性冲击',
    turnover_proxy:'成交额代理',streak:'连续涨停',boards5:'5 日内涨停',failed5:'5 日内炸板',seal_gap:'距涨停价'
  }
  const actions = {filled:'成交',watch:'只观察',cash:'现金不足',suspended:'停牌',risk_warning:'风险限制',outside_band:'价格越界',
    limit_up:'开盘涨停',delisted:'已退市',lot_size:'不足最低申报量',writeoff:'退市核销'}
  const keys=Object.keys(names)
  const nfmt = n => Number(n).toLocaleString('zh-CN',{maximumFractionDigits:0})
  const fixed = (n,d=2) => n==null?'—':Number(n).toFixed(d)
  const pct = (n,d=2) => n==null?'—':((n*100).toFixed(d)+'%')
  const sign = n => n>0?'+':''
  const change = (n,d=2) => n==null?'—':sign(n)+pct(n,d)
  const tone = n => n>0?'pos':n<0?'neg':''
  const colored = n => `<span class="${tone(n)}">${change(n)}</span>`
  const amount = n => '¥'+nfmt(n)
  const ticker = (s,d) => s==='300114'&&d>='2025-02-17'?'302132':s
  const keyLabel = k => names[k] + (data.choice===k?' · 已锁定':'')
  const options = () => keys.map(k=>`<option value="${k}">${keyLabel(k)}</option>`).join('')
  const cells = r => '<tr>'+r.map(v=>`<td>${v}</td>`).join('')+'</tr>'
  const table = (id,html) => $(id).tBodies[0].innerHTML = html
  const tile = (tag,val,c='') => `<div><span>${tag}</span><strong class="${c}">${val}</strong></div>`
  const pair = (tag,val) => `<div class="pulseRow"><span>${tag}</span><b>${val}</b></div>`
  const clamp = (value,min,max) => Math.max(min,Math.min(max,value))
  let phase='validation', view='replay', key='quant_xgb', baseline='market@35'
  let section=data.stages[phase], idx=section.stop
  let scale, chartLines
  $('model').innerHTML=options()
  $('base').innerHTML=options()

  function setFilters() {
    section=data.stages[phase]
    idx=clamp(idx,section.start,section.stop)
    if (key===baseline) baseline=key==='market@35'?'legacy':'market@35'
    $('model').value=key
    $('base').value=baseline
    for (const o of $('base').options) o.disabled = o.value===key
    $('period').textContent=`${section.first} 至 ${section.last}　${nfmt(data.symbols)} 只股票　${section.stop-section.start} 个交易日　初始本金 100 万元`
    for (const b of document.querySelectorAll('[data-phase]')) b.setAttribute('aria-pressed',b.dataset.phase===phase)
    for (const b of document.querySelectorAll('[data-view]')) {
      b.setAttribute('aria-pressed',b.dataset.view===view)
      $(b.dataset.view).hidden=b.dataset.view!==view
    }
    $('heading').textContent={replay:'每天选前三只，净收益如何？',comparison:'同一股票池，逐项比较策略',evidence:'牛熊、量能与选股依据'}[view]
    if (view==='replay') {
      performance()
      draw()
      focusDay(idx)
    } else if (view==='comparison') comparison()
    else evidence()
  }

  function performance() {
    const a=section.accounts[key]
    const c=section.costs[key]
    $('metrics').innerHTML=[
      tile('累计净收益',change(a.net_return),tone(a.net_return)),tile('最大回撤',pct(a.max_drawdown)),
      tile('平仓胜率',pct(a.trade_win)),tile('日胜率',pct(a.day_win)),tile('平均仓位',pct(a.avg_exposure,1)),
      tile('平仓批次',nfmt(a.trades))].join('')
    $('legend').innerHTML=[names[key],names[baseline],'沪深 300'].map(s=>`<span>${s}</span>`).join('')
    $('signal').min=dates[section.start]
    $('signal').max=dates[section.stop]
    $('costs').innerHTML='<div class="costGrid">'+[
      tile('期末净值',amount(a.final)),tile('税费合计',amount(a.fees)),tile('滑点合计',amount(a.slippage)),
      tile('零摩擦收益',change(c.free.net_return),tone(c.free.net_return)),
      tile('单边 15 bp 收益',change(c.slip15.net_return),tone(c.slip15.net_return))].join('')+'</div>'
    $('logic').textContent=`${nfmt(a.attempts)} 笔买入委托中有 ${nfmt(a.buy_filled)} 笔成交，卖出顺延 ${nfmt(a.sell_deferred)} 次，期末 ${nfmt(a.open_count)} 批仍按收盘价估值。平仓胜率只计已结算的买入批次。完整信号组共 ${nfmt(a.closed_groups)} 组，盈利占 ${pct(a.group_win)}。日胜率含空仓，回撤从历史净值峰值计算。基准成本按单边滑点 5 bp，佣金双边万 2.5 且每笔至少 5 元，过户费双边十万分之一，印花税卖出万 5。`
  }

  function draw() {
    if (view!=='replay') return
    const {start,stop}=section
    const W=$('curve').clientWidth, H=$('curve').clientHeight
    if (!W||!H) return
    const left=W<400?42:55,right=W-11,top=31,bottom=H-99
    const n=stop-start
    const series=k=>[0,...section.accounts[k].daily.map(r=>r[0]/section.accounts[k].initial-1)]
    chartLines = [series(key),series(baseline),market.slice(start,stop+1).map(m=>m.index_close/market[start].index_close-1)]
    const dd=[0,...section.accounts[key].daily.map(r=>r[2])]
    const trough=Math.max(.01,...dd)
    const all=chartLines.flat()
    const span=Math.max(.025,Math.max(...all)-Math.min(...all))
    const exponent=10**Math.floor(Math.log10(span/4))
    const gap=([1,2,2.5,5,10].find(k=>k*exponent>=span/4)||10)*exponent
    const hi=Math.max(1,Math.ceil(Math.max(...all)/gap))
    const lo=Math.min(0,Math.floor(Math.min(...all)/gap))
    const x=i=>left+(right-left)*(i-start)/n
    const y=v=>top+(bottom-top)*(hi-v/gap)/(hi-lo)
    const z=v=>bottom+12+v/trough*38
    const text=(px,py,t,anchor='middle',css='')=>`<text x="${px}" y="${py}" text-anchor="${anchor}" class="${css}">${t}</text>`
    const line=(x1,y1,x2,y2,stroke,w=1)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${w}"/>`
    const path=(a,ty)=>a.map((v,i)=>(i?'L':'M')+x(i+start).toFixed(2)+' '+ty(v).toFixed(2)).join('')
    let html=''
    for(let j=lo;j<=hi;j++){
      const yy=y(j*gap)
      html+=line(left,yy,right,yy,j?'#e3eaf3':'#acbacc')
      html+=text(left-7,yy+4,pct(j*gap,gap<.01?1:0),'end')
    }
    const ticks=W<450?2:W<700?3:5
    for(let j=0;j<=ticks;j++) {
      const day=start+Math.round(j*n/ticks)
      const t=dates[day].slice(0,7)
      html+=text(x(day),H-5,t,j===0?'start':j===ticks?'end':'middle')
    }
    const colors=['#384ed1','#ac710e','#8191a9']
    for(let j=2;j>=0;j--) {
      html+=`<path d="${path(chartLines[j],y)}" fill="none" stroke="${colors[j]}" stroke-width="${j===0?2.5:1.5}" stroke-linejoin="round" ${j===1?'stroke-dasharray="5 3"':''}/>`
    }
    html+=text(left-7,z(0)+8,'回撤','end')+line(left,z(0),right,z(0),'#d0dbea')
    html+=`<path d="${path(dd,z)} L${right} ${z(0)} Z" fill="#dee6fc" stroke="#95a8ea" stroke-width="1"/>`
    html+=text(left-7,z(trough)+3,'−'+pct(trough,0),'end')
    const band=H-35
    html+=text(left-7,band+10,'牛熊','end')
    let k=start
    while(k<stop) {
      const state=market[k].quant_state
      const color=state==='偏牛'?'#dc677b':state==='偏熊'?'#209782':'#becbde'
      const first=k++
      while(k<stop&&market[k].quant_state===state)k++
      html+=`<rect x="${x(first)}" y="${band}" width="${x(k)-x(first)+.16}" height="11" fill="${color}"/>`
    }
    $('svg').innerHTML=html+'<g id="cursor"></g>'
    $('curve').setAttribute('aria-valuemin',start)
    $('curve').setAttribute('aria-valuemax',stop)
    scale={left,right,W,x,y,band,colors,text,line}
    pointer()
  }

  function pointer() {
    if (!scale || !$('cursor')) return
    const {W,x,y,band,colors,text,line}=scale
    const px=x(idx)
    const j=idx-section.start
    const label=`${dates[idx]}　${change(chartLines[0][j])}`
    const width=163
    const l=clamp(px-width/2,0,W-width)
    let html=line(px,25,px,band+11,'#45536e',1.1)
    html+=`<rect x="${l}" y="0" width="${width}" height="24" fill="#1b3656" rx="5"/>`+text(l+width/2,16,label,'middle','selected')
    for (let n=2;n>=0;n--) html+=`<circle cx="${px}" cy="${y(chartLines[n][j])}" r="${n===0?4.5:3.5}" stroke="#fff" stroke-width="1.5" fill="${colors[n]}"/>`
    $('cursor').innerHTML=html
    $('curve').setAttribute('aria-valuenow',idx)
    $('curve').setAttribute('aria-valuetext',label)
  }

  function vote(name,v) {
    return `<div class="${v>0?'up':v<0?'down':''}">${name}<b>${v>0?'偏多':v<0?'偏空':'中性'}</b></div>`
  }
  function describe(r) {
    if (r.pressure) return '波动或回撤触发压力限制，多维策略暂停接力。'
    if (r.quant_state==='偏牛') return r.width>.55&&r.etf_vote===1&&r.drawdown<.06?'广度、ETF 和回撤均满足长趋势门槛。':'牛市长趋势条件未齐，多维策略采用 20 日趋势。'
    if (r.relay) return '接力强度、晋级率和小盘相对强弱均达标，多维策略允许短线。'
    if (r.quant_state==='偏熊') return '接力条件未齐，多维策略暂停新买，继续管理已有仓位。'
    return '接力条件未齐，多维策略按 20 日趋势控制预算。'
  }

  function focusDay(i) {
    idx=clamp(i,section.start,section.stop)
    const r=market[idx]
    const d=r.date
    $('signal').value=d
    $('prevDay').disabled=idx===section.start
    $('nextDay').disabled=idx===section.stop
    $('state').textContent=r.quant_state
    $('state').className=r.quant_state==='偏牛'?'pos':r.quant_state==='偏熊'?'neg':''
    $('votes').innerHTML=vote('指数趋势',r.trend_vote)+vote('市场广度',r.width_vote)+vote('四只 ETF',r.etf_vote)
    $('pulse').innerHTML=
      pair('站上 60 日线',pct(r.width,1)+' / '+nfmt(r.available)+' 只')+
      pair('50 / 300 / 500 / 1000', [r['510050'],r['510300'],r['510500'],r['512100']].map(v=>sign(v)+v).join(' / '))+
      pair('沪深成交额',nfmt(r.amount/1e8)+' 亿元')+
      pair('量能 5 日 / 前 60 日',fixed(r.amount_5_60)+' · '+r.persistent)+
      pair('连板 / 最高 / 晋级率',r.lianban+' 只 / '+r.height+' 板 / '+pct(r.promotion,1))+
      pair('炸板率 / 小盘相对强弱',pct(r.broken_rate,1)+' / '+change(r.style_spread,1))+
      pair('20 日波动 / 60 日回撤',pct(r.sigma,1)+' / '+pct(r.drawdown,1))
    $('explanation').textContent=describe(r)
    const [h,risk,method,picks]=data.plans[key][idx]
    const legacy=['legacy','market@35','full@35'].includes(method)
    const short=h<5&&method!=='all2'&&!legacy
    const fixedPolicy=key.startsWith('net')||key.startsWith('ic')||legacy&&!key.startsWith('matched')||key==='all2'
    const route=key.startsWith('matched')?'对照':fixedPolicy?'固定方案':key.startsWith('quant')||key.endsWith('_xgb')||key==='no_volume'?'多维方案':'传统四票 '+r.state
    const day=section.accounts[key].daily[idx-section.start]
    $('when').textContent=d+' 收盘前三名'
    const bought=day?.[4].filter(e=>e[1]>0).length||0
    $('result').innerHTML=!day?(d===data.as_of?'末日仅排名':'区间结束，仅列排名'):risk===0?'只观察，不新买':!bought?'无成交':day[3]==null?'本组尚未结清':'本组已结算　'+colored(day[3])
    $('plan').textContent=`${route}　计划持有 ${h} 个交易日　预算系数 ${pct(risk,1)}　${day?dates[idx+1]+' 开盘 · 成交 '+bought+' / 3 只':'本阶段没有下一交易日'}`
    $('scoreName').textContent=legacy?'上涨评分':method.startsWith('ic')?'因子分':'预测净收益'
    const grades=['收盘涨停','盘中触板','近 5 日涨停','近期强势','后备候选']
    table('ranks',picks.map(([s,score,board,trend,streak],n)=>{
      const why=legacy?'v5 排序':method==='all2'?'全池回归':short?(streak>1?streak+' 连板':grades[board]):trend===0?'趋势确认':(3-trend)+' 项趋势确认'
      const a=day?.[4][n]
      const buy=!a?'未到执行日':a[1]?nfmt(a[1])+' 股':actions[a[0]]||'未成交'
      const sell=a?.[3]!=null?dates[a[3]]+(a[0]==='writeoff'?' 核销':''):a?.[1]?'持仓中':'—'
      const val=method.startsWith('ic')?fixed(score,4):legacy?pct(score):change(score)
      return cells([n+1,`<b class="ticker">${ticker(s,d)}</b>`,why,val,buy,sell,colored(a?.[2])])
    }).join(''))
    $('rankNote').textContent='按信号日归集，显示本区间内的后续成交。尚未完整结算时不计算整组收益。未成交不以第四名替补。'+(legacy?'上涨评分不代表可兑现收益。':method.startsWith('ic')?'因子分用于排序，不能直接解释为收益率。':'预测值为参考预算下的回归估计，实际订单金额和费用可能不同。')
    const tie=data.ties[method]?.[idx]
    if(tie?.[1]) {
      $('rankNote').textContent= tie[0]+' 只股票与第三名处于同一档且分数相同，其中 '+tie[1]+' 只因代码顺序未入选。'+$('rankNote').textContent
    }
    const current=section.accounts[key].daily[idx-section.start-1]
    $('atDate').innerHTML=[['账户',change(chartLines[0][idx-section.start])],['对照',change(chartLines[1][idx-section.start])],['沪深 300',change(chartLines[2][idx-section.start])],['仓位',pct(current?.[1]||0,1)]].map(([name,val])=>`<span>${name} <b>${val}</b></span>`).join('')
    pointer()
  }

  function comparison(){
    const a=section.accounts
    const order=$('order').value
    const items=keys.slice()
    if(order!=='family') items.sort((k,l)=>(a[k][order]-a[l][order])*(order==='max_drawdown'?1:-1))
    const b=section.benchmark
    $('choice').textContent=`2024–25 从三种动态仓位中按净收益减最大回撤选出「${names[data.choice]}」，其他方案独立列示。此区间沪深 300 价格指数 ${change(b.net_return)}，最大回撤 ${pct(b.max_drawdown)}。`
    table('compare',items.map((k,i)=>{
      const v=a[k]
      const row=[`<button class="tableBtn" data-key="${k}">${keyLabel(k)}</button>`,colored(v.net_return),pct(v.max_drawdown),
        pct(v.trade_win),pct(v.day_win),pct(v.avg_exposure,1),pct(v.fill_rate,1),amount(v.fees+v.slippage),v.open_count,nfmt(v.trades)]
      const cls=(k===key?'chosen ':'')+(order==='family'&&[3,8,13,16,18].includes(i)?'split':'')
      return cells(row).replace('<tr>',`<tr class="${cls}">`)
    }).join(''))
  }
  const interval=values=>values?'['+values.map(v=>fixed(v*100)).join(', ')+'] 个百分点':'—'
  function evidence() {
    table('tieTable',Object.entries(data.ranking[phase]).map(([k,v])=>{
      const c=v.counts, r=v.ridge.stats
      return cells([names[k],`${c.ties} / ${c.days}`,`${c.active_ties} / ${c.active}`,
        colored(v.base.net_return),colored(v.reverse.stats.net_return),colored(r.net_return),pct(r.trade_win),pct(r.max_drawdown)])
    }).join(''))
    const a=section.activity
    const s=a.standardized
    let message='当前区间没有两组各满 10 天的牛熊档，暂不计算分层差异。'
    if(s) message=`按可比牛熊档的天数加权，覆盖 ${s.days} 个信号日。缩量日相对非缩量日，平均连板数相差 ${sign(s.diff.lianban)}${fixed(s.diff.lianban)} 只，达到接力门槛的日占比相差 ${sign(s.diff.relay)}${fixed(s.diff.relay*100)} 个百分点。`+
        (s['20'].ci?`接力门槛达标率之差的 20 日区块区间为 ${interval(s['20'].ci.relay)}。`:'有效抽样不足，不报告区间。')
    $('conditional').textContent=message
    table('joint',Object.entries(a.cells).map(([k,v])=>cells([...k.split('/'),v.n,fixed(v.lianban),pct(v.three,1),pct(v.relay,1),pct(v.width,1)])).join(''))
    const rows=[]
    for(const group of ['quant_state','pressure','persistent','relay']){
      const levels=section.conditional[group]
      for(const [k,entry] of Object.entries(levels)){
        const name=group==='pressure'?(k==='True'?'压力期':'非压力期'):group==='relay'?(k==='True'?'接力达标':'接力未达标'):k
        rows.push(cells([name,`${entry.common} / ${entry.signals}`,...['net2','net3','net20','net60'].map(tag=>colored(entry[tag].net)),colored(entry.index20)+'（'+entry.index_n+' 日）']))
      }
    }
    table('terms',rows.join(''))
    table('pairs',Object.entries(section.paired).map(([k,v])=>cells([k.split('/').map(item=>names[item]).join(' − '),
      fixed(v[0].difference*100)+' 个百分点',...v.map(x=>interval(x.ci))])).join(''))
    table('ic',Object.entries(section.sorts).map(([k,v])=>cells([names[k],v.days,fixed(v.ic,4),
      ...(v.quintiles||Array(5).fill(null)).map(n=>colored(n))])).join(''))
    const month=dates[idx].slice(0,7)
    const book=data.factors[month]
    $('learned').innerHTML=book?`<h3>${month} 打分时选用的因子</h3><p>独立因子组合在月初回看最多 504 个信号日，每日最少 10 个已结算样本。括号内为单个因子的有效天数，正负号代表排序方向。</p>`+
        Object.entries(book).map(([k,v])=>`<p><b>${names[k]}</b>　${Object.entries(v.weights).map(([f,n])=>factors[f]+' '+change(n,1)+'（'+v.days[f]+' 日）').join('，')||'采用预设后备因子'}。</p>`).join(''):''
  }

  function download() {
    const rows=[['策略','信号日','多维状态','持有期','预算系数','次日','排名','证券代码','分数','买入状态','股数','退出状态','退出日期','单笔净收益','整组净收益','次日收盘净值','次日仓位','次日回撤']]
    for(let j=section.start;j<=section.stop;j++){
      const [h,risk,method,picks]=data.plans[key][j]
      const daily=section.accounts[key].daily[j-section.start]
      const next=daily?dates[j+1]:''
      for(let n=0;n<3;n++){
        const e=daily?.[4][n]
        const buy=e?.[1]?'成交':e?actions[e[0]]:'未到执行日'
        const sell=!e?.[1]?'':e[0]==='writeoff'?'退市核销':e[3]!=null?'卖出':'持仓中'
        rows.push([names[key],dates[j],market[j].quant_state,h,risk,next,n+1,ticker(picks[n][0],dates[j]),picks[n][1],buy,e?.[1],sell,
          e?.[3]!=null?dates[e[3]]:'',e?.[2],daily?.[3],daily?.[0],daily?.[1],daily?.[2]])
      }
    }
    const csv=rows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')
    const link=document.createElement('a')
    link.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}))
    link.download='A股量化研究台-'+key+'-'+phase+'.csv'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),5000)
  }
  $('csv').addEventListener('click',download)
  $('order').addEventListener('change',comparison)
  $('model').addEventListener('change',e=>{key=e.target.value;setFilters()})
  $('base').addEventListener('change',e=>{baseline=e.target.value;setFilters()})
  $('signal').addEventListener('change',e=>{
    const d=e.target.value
    const j=d?dates.findLastIndex(x=>x<=d):-1
    focusDay(j<0?section.start:j)
  })
  document.querySelectorAll('[data-phase]').forEach(b=>b.addEventListener('click',()=>{
    const atEnd=idx===section.stop
    phase=b.dataset.phase
    if(atEnd)idx=data.stages[phase].stop
    setFilters()
  }))
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>{view=b.dataset.view;setFilters()}))
  $('compare').addEventListener('click',e=>{
    const el=e.target.closest('button[data-key]')
    if(!el) return
    key=el.dataset.key
    view='replay'
    setFilters()
    window.scrollTo(0,0)
    $('model').focus({preventScroll:true})
  })
  $('nextDay').addEventListener('click',()=>focusDay(idx+1))
  $('prevDay').addEventListener('click',()=>focusDay(idx-1))
  $('curve').addEventListener('keydown',e=>{
    const i={ArrowLeft:idx-1,ArrowRight:idx+1,Home:section.start,End:section.stop,PageUp:idx-20,PageDown:idx+20}[e.key]
    if(typeof i==='number'){e.preventDefault();focusDay(i)}
  })
  function move(e){
    if(!scale) return
    const offset=e.clientX-$('curve').getBoundingClientRect().left
    const j=Math.round((offset-scale.left)/(scale.right-scale.left)*(section.stop-section.start))+section.start
    if(j!==idx)focusDay(j)
  }
  $('curve').addEventListener('pointerdown',move)
  $('curve').addEventListener('pointermove',e=>{if(e.buttons===1)move(e)})
  new ResizeObserver(draw).observe($('curve'))
  setFilters()
})()
