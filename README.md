# AKShare 选股器 v4.0.0

在本机筛选沪深京 A 股。输入股票池与截止日，按收盘价、涨跌幅、量比或次日上涨评分排序。点选一行即可查看 K 线、成交量、均线和逐日验证结果。星标与股票池保存在浏览器内，CSV 只导出当前筛选结果。

![选股器的离线演示，所有数据均为模拟值](docs/screener.png)

## 在 Windows 上启动

已安装依赖时，双击 `start.cmd`。首次安装可使用 Python 3.11，在项目目录的 PowerShell 中运行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
```

在 macOS 或 Linux 上，用 Python 3.11 创建虚拟环境，安装相同依赖，再运行 `python app.py --open`。服务只监听本机。关闭启动窗口或按 Ctrl+C 停止。端口被占用时可用 `python app.py --port 8766 --open`。

- [真实行情](http://127.0.0.1:8765/) 会把股票代码和日期发往行情供应商。默认 8 只，每次最多 20 只。名单便于试用，不代表推荐。部分股票只有交易市场和代码。
- [离线演示](http://127.0.0.1:8765/?demo) 使用固定种子的模拟数据，不需要访问行情服务。模拟工作日未扣除交易所节假日。
- 顶栏可切换来源。真实行情失败时，页面会列出具体股票和原因。若没有成功的股票，可重试或手动切换到演示。
- 同一股票、截止日、行情模式、模型和参考批次的完整结果可在本机复用 5 分钟。参考行情缺失或延迟时会提示，下次筛选自动重试。点击「刷新筛选」会重新取数，切换到自选股和返回工作台时可直接复用。页面标注复用数量与个股缓存时间。

## 查看量价、大盘和 ETF

点击股票，再点右侧「因子评价」。表中量比与个股实际收盘日对应。相同截止日的股票若有停牌，可能显示不同日期的市场环境。

![因子评价的离线演示，所有数据均为模拟值](docs/factors.png)

- **成交量**用当日成交量除以前 20 日均量。达到 1.5 倍算放量，不超过 0.7 倍算缩量，其余为常量。个股量价方向按后复权计算。
- **大盘**用沪深 300 指数。收盘高于 60 日均线、20 日均线在 60 日线上方、近 20 日收益为正时判偏牛，三项全反向判偏熊，其余为震荡。
- **四只 ETF**为上证 50（510050）、沪深 300（510300）、中证 500（510500）、中证 1000（512100）。点击基金名可查看均线、相对表现和距 20 日高点的幅度。评分在 −3 至 +3 之间，缺行情时显示未知。基金属于参考品种，股票池仍接收沪深京 A 股代码。

「模型」可切换原模型、相对价格、量价、量价与大盘、全因子，以及四种新组合的收缩版。切换后重新评分，历史验证和排名使用相同模型。收缩版把 35% 的模型输出与 65% 的当时历史上涨频率相加。CSV 包含评分模型、量价、大盘和四只基金的分项证据。

**默认仍为 v3.1 原模型。** 2024 年选中「相对价格 · 收缩」。在 2025 年至 2026 年 12 月 28 日的 11,424 条配对样本上，三池平均前三名上涨率相对全池高 0.97 个百分点，原模型高 1.16 个百分点。候选未满足事先写下的替换条件。可查看[选型标准](docs/factor-protocol.md)、[真实训练结果和复跑命令](docs/factor-results.md)。

## 如何读结果

模型使用后复权日线，每只股票单独训练。列表和图表优先显示未复权价格。若无法对齐，会注明后复权。截止日是上限，停牌或休市时以个股实际末日为准。

**上涨评分未经校准。** 分数高于 50 表示模型判断下一交易日收盘价上涨。模型与基准在同一批样本上逐日验证。点击「历史验证」比较准确率和误差。短期方向命中率无法证明策略获利，仅供研究。

在顶栏打开「排名验证」，选择每天取前几名和验证窗口（20、60 或 120 日）。表格逐日比较这些股票和整个股票池的次日上涨率。点击日期可展开入选股票、历史评分和实际结果。验证使用当前股票池或自选股全体成员，忽略当前评分门槛和列排序。

![离线演示的排名窗口，展开日期查看当时的入选股票](docs/ranking.png)

旧版的两组短窗口验证与本次配对复验的日期和样本不同，详见[历史方法与局限](DOCUMENTATION.md)。

## 命令行与测试

在已安装依赖的环境中运行。批量验证从代码文件中抽样，文件每行一个六位代码。

```bash
python akshare_nextday_prob.py
python akshare_nextday_prob.py --model price@35
python evaluate_predictor.py --file docs/default-pool.txt --stocks 8 --periods 20 --top-k 3 --model full
python evaluate_predictor.py --file docs/default-pool.txt --stocks 8 --periods 20 --top-k 3 --seed 42
python -m pip install pytest
python -W error -m pytest -q
node --test tests/chart.test.mjs tests/factors.test.mjs
```

模型参数支持 `legacy`、`price`、`volume`、`market` 和 `full`。后四种可加 `@35` 后缀。网页和单股命令行会额外查询五个参考品种。依赖参考数据的模型遇到缺口时会跳过无效的历史特征日，若最新输入不足则明确报错。

单股命令行将查询写入本地 `logs/query.log`。网页运行无需 Node.js。可选的浏览器回归测试使用 Node.js 22、Playwright 和 Edge，运行前需启动本地服务并让 Node.js 能够加载 `playwright` 模块。

```bash
node tests/ui.cjs
```

## 版本记录

| Git 标签 | 该阶段交付 | 查阅入口 |
| --- | --- | --- |
| [v3.2.0](https://github.com/Ba1rd/AKShare_stock_selection/tree/v3.2.0) | 固定检验协议，接入量能、指数和四只 ETF | [评价方法](docs/factor-protocol.md) |
| [v3.3.0](https://github.com/Ba1rd/AKShare_stock_selection/tree/v3.3.0) | 分组训练，逐日复算标签和历史频率 | [模型特征](predictor.py) |
| [v3.4.0](https://github.com/Ba1rd/AKShare_stock_selection/tree/v3.4.0) | 按 2024 年结果选型并冻结，用后续日期和独立股票池复验 | [复验结果](docs/factor-results.md) |
| [v4.0.0](https://github.com/Ba1rd/AKShare_stock_selection/tree/v4.0.0) | 集成网页、命令行和 CSV，修正量比边界和行情延迟时的缓存 | [筛选与验证](app.py) |

前三个标签用于追溯开发过程。使用完整选股器请选 `v4.0.0`。应用版本和默认评分方案分别标注，旧模型仍可作跨版本对照。
