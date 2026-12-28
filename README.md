# AKShare 选股器

在本机筛选沪深京 A 股。输入股票池与截止日，按收盘价、涨跌幅或次日上涨评分排序。点选一行即可查看 K 线、成交量、均线和逐日验证结果。星标与股票池保存在浏览器内，CSV 只导出当前筛选结果。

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
- 同一股票、截止日和行情模式的完整结果可在本机复用 5 分钟。点击「刷新筛选」会重新取数，切换到自选股和返回工作台时可直接复用。页面标注复用数量与个股缓存时间。

## 如何读结果

模型使用后复权日线，每只股票单独训练。列表和图表优先显示未复权价格。若无法对齐，会注明后复权。截止日是上限，停牌或休市时以个股实际末日为准。

**上涨评分未经校准。** 分数高于 50 表示模型判断下一交易日收盘价上涨。模型与基准在同一批样本上逐日验证。点击「历史验证」比较准确率和误差。短期方向命中率无法证明策略获利，仅供研究。

在顶栏打开「排名验证」，选择每天取前几名和验证窗口（20、60 或 120 日）。表格逐日比较这些股票和整个股票池的次日上涨率。点击日期可展开入选股票、历史评分和实际结果。验证使用当前股票池或自选股全体成员，忽略当前评分门槛和列排序。

![离线演示的排名窗口，展开日期查看当时的入选股票](docs/ranking.png)

两组固定名单的历史验证中，前三名次日上涨率相对全池分别低 0.29 和高 3.61 个百分点。模型方向准确率在两组中都低于多数类基准。详见[验证明细、复跑方式和局限](DOCUMENTATION.md)。

## 命令行与测试

在已安装依赖的环境中运行。批量验证从代码文件中抽样，文件每行一个六位代码。

```bash
python akshare_nextday_prob.py
python evaluate_predictor.py --file docs/default-pool.txt --stocks 8 --periods 20 --top-k 3 --seed 42
python -m pip install pytest
python -W error -m pytest -q
node --test tests/chart.test.mjs
```

单股命令行将查询写入本地 `logs/query.log`。网页运行无需 Node.js。可选的浏览器回归测试使用 Node.js 22、Playwright 和 Edge，运行前需启动本地服务并让 Node.js 能够加载 `playwright` 模块。

```bash
node tests/ui.cjs
```
