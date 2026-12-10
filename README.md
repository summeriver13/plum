<div align="center">

# Plum

**A 股量化回测引擎 · 交易制度建模 · 统计诊断**

[![CI](https://github.com/summeriver13/plum/actions/workflows/ci.yml/badge.svg)](https://github.com/summeriver13/plum/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)

</div>

Plum 按 A 股市场制度建模，不把制度留给策略兜底：板块涨跌停、T+1 可用、整手与价格笼子、
佣金与印花税、除权除息、停牌与退市清算，都在引擎里显式实现。

回测的另一半是裁决。Purged CV、Walk-Forward、分位归因、容量曲线、配对差异、置换安慰剂，
以及在冻结模型上做单点干预的反事实诊断，都是可以直接调用的原语，而不是文档里的建议。

Python 3.12+ · MIT · 依赖由 [uv](https://docs.astral.sh/uv/) 管理 · 不含行情数据也能跑通全部测试

## 设计取向

- **制度在引擎里**。涨跌停先剥交易所前缀再判幅度：创业板、科创板 20%，不按统一的 10% 一刀切，否则会把合法的 +20% 买单判成超限。
- **金额走 `Decimal`**。撮合、费用与账本不经过 float，报表再转 float 展示。
- **读数要能过闸**。年化只是一个数字，t 值、配对差、安慰剂分布与多重试验校正才是结论。
- **分层单向依赖**。引擎只认 Protocol，不 import 因子实现；单独拿 `rule` 算涨跌停，不会拖入整条链。

## 核心能力

### A 股交易规则

| 规则 | 实现 |
| --- | --- |
| 板块涨跌停 | 主板 10%、创业板与科创板 20%、北交所 30%；ST 主板与创业板 5%（科创板、北交所不变） |
| 整手与委托 | 主板与创业板 100 股整手、科创板 200 股起可带零股；限价与市价单笔上限；最小价格变动 |
| 交易成本 | 佣金万分之二（最低 5 元）+ 过户费万分之零点二 + 卖出印花税万分之五；ETF 独立口径：万分之零点五、无最低收费与印花税 |
| 撮合约束 | T+1 可用、单笔 ≤ 当日成交额 × 参与率（默认 10%）、平方根冲击 ΔP/P = k·√(Q/ADV)、涨跌停拒单与成交价裁剪 |
| 公司行为 | 现金分红、送转股、配股、拆分按复权因子调整持仓数量与成本 |
| 退市 | 退市注册表驱动：拦截买入、日终清算僵尸持仓、按最后收盘价结损并写入结果元数据 |

### 两种回测范式

| 范式 | 入口 | 用途 |
| --- | --- | --- |
| 事件驱动 | `Engine.run(symbols, start, end, strategy)` | 逐日撮合，产出权益曲线、成交与委托日志、停泊记录与归因 |
| 目标权重 | `run_weights(weights, prices, cost_bp=20.0)` | 任意 `(datetime, symbol, weight)` 表 → 逐期收益、净值、换手、费用、回撤 |
| 完整流水线 | `BacktestRunner(strategy_class=..., start=..., end=...)` | 选股 → 回测 → 报告，结果按家族/策略/时间落到 `data/results/` |

`run_weights` 的口径：t 日收盘定价，收益算到下一个调仓日；有 `adj_factor` 一律用复权价；
停牌与退市同一种处理，取最后一个有效价；从头到尾没有价格的标的买不进，那部分权重落成现金；
换手按 `0.5 × Σ|目标权重 − 调仓前实际权重|` 计，权重表没变但价格漂移也算换手。
给 `capital` 与 `lot_size=100` 就按整手买入，费用走逐笔最低佣金口径。

事件驱动引擎产出 `BacktestResult`：权益曲线、成交与委托日志、停泊记录、子策略归因与元数据；
写盘后目录里有 `report.md`、`report.json`、权益曲线与成交明细，`metadata.json` 带 run_id 与
数据副本指纹，复核读数前先比指纹。

### 统计与反过拟合诊断

| 要回答的问题 | 入口 | 口径 |
| --- | --- | --- |
| 一组分数能赚多少 | `analysis/rank_model` | 加权岭回归、截面 IC、分位组合、缓冲带换手控制 |
| 换一个决定会不会更好 | `analysis/diagnostics` | 逐期配对差与 t 值、同日置换安慰剂、冻结模型 `do(z_j = 0)` 单点干预 |
| 参数是不是挑出来的 | `analysis/screening` | 按累计搜索格数抬高 t 门槛，DSR 不低于 0.95 才算过闸 |
| 交叉验证怎么切 | `analysis/crossval`、`analysis/walk_forward` | 按标签区间 purge + embargo；滚动再训练只收已实现的标签 |
| 能装多少钱 | `analysis/capacity` | 参与率与冲击约束下的容量曲线、容量表 |
| 小资金的真实损耗 | `analysis/costs` | 整手取整 + 每笔最低佣金 + 印花税 |
| 收盘信号买得进吗 | `analysis/execution` | 次日开盘成交，涨停与停牌跳过，跌停顺延 |
| 是不是只骑了小市值 beta | `analysis/baselines` | 全池等权与基准对照，超额只在这里算一次 |
| 只在某种市场状态下有效吗 | `analysis/regime` | 用可观测状态分组 + Welch t 检验，不做事后牛市熊市标签 |

### 扩展方式

- 策略：实现 `plum.strategy.base.Strategy` Protocol，或继承 `BaseStrategy`；示例策略在 `src/plum/strategy/native/`。
- 家族：`register_strategy_family(模块前缀, 家族名)` 把回测结果分目录，引擎侧不写死任何家族名。
- 执行：`engine/paper`（时钟、行情、券商）与 `engine/live`（网关、风控、对账、账本、通知）走同一套账户与规则。

## 架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="Plum 分层架构图" src="docs/assets/architecture-light.svg" width="100%" />
</picture>

图中箭头由依赖方指向被依赖方。引擎只 import `rule`、`data`、`config`，不引用任何具体因子实现；
策略在回调里拿到 `Bar` 与 `Portfolio`，用 `Signal` 表达意图。分层白名单写在 `tests/test_layering.py`。

## 快速开始

### 安装

```bash
git clone https://github.com/summeriver13/plum.git
cd plum
uv sync
```

作为依赖接入其它项目（本地路径，可编辑）：

```bash
uv add --editable ../plum
```

默认索引写在 `pyproject.toml` 的 `[[tool.uv.index]]`（阿里云镜像），需要换源就改这一段。

### 最小示例：一张权重表跑成净值

下面的脚本不读任何数据文件，合成 4 只标的 24 个月的行情，按月等权调仓，扣 20bp 成本并打印指标。
存成 `demo.py` 后运行：

```python
import numpy as np
import pandas as pd

from plum.engine.backtest.analysis.weights import run_weights

# 合成行情：4 只标的、24 个月，纯内存
rng = np.random.default_rng(3)
dates = pd.date_range("2022-01-31", periods=25, freq="ME")
symbols = ["600000.SH", "000001.SZ", "300750.SZ", "600519.SH"]
close = 20.0 * np.cumprod(1.0 + rng.normal(0.012, 0.07, (len(dates), len(symbols))), axis=0)
prices = (
    pd.DataFrame(close, index=dates, columns=symbols)
    .stack()
    .rename_axis(["datetime", "symbol"])
    .rename("close")
    .reset_index()
)

# 每月末等权持有 4 只
weights = pd.DataFrame(
    [(day, symbol, 0.25) for day in dates for symbol in symbols],
    columns=["datetime", "symbol", "weight"],
)

run = run_weights(weights, prices, cost_bp=20.0)
for name, value in run.stats.items():
    print(f"{name}: {value:.3f}")
print(run.periods[["gross", "net", "turnover"]].tail())
```

```bash
uv run python demo.py
```

```text
期数: 24.000
每年期数: 12.008
年化: 0.090
t值: 1.040
Sharpe: 0.736
最大回撤: -0.071
平均换手: 0.045
平均仓位: 1.000
年化费用bp: 10.836
               gross       net  turnover
2023-08-31  0.087706  0.087645  0.030417
2023-09-30 -0.021083 -0.021104  0.010566
2023-10-31 -0.005639 -0.005668  0.014687
2023-11-30 -0.026135 -0.026192  0.028540
2023-12-31  0.050183  0.050115  0.033956
```

随机种子固定，输出逐位可复现。合成数据上的年化与 t 值没有经济含义，只用来确认链路是通的。

### CLI

```bash
uv run python main.py --help
uv run python main.py run --strategy plum.strategy.native.tsmom.TimeSeriesTrendStrategy
```

`run` 需要一个完整的行情副本（见下节），并按 `src/plum/config/strategies.toml` 的预设名或完整类路径
加载策略。公开仓不带预设文件，请直接给类路径。

### 自检

```bash
uv run python -m pytest -q      # 单元与集成测试，全部用合成数据
uv run ruff check .             # lint
uv run basedpyright             # 类型检查，0 errors
```

## 数据

仓库不含行情数据。`data/connectors` 只保留 BaoStock 的兼容读取，数据重建走下面的脚本。
`tests/` 用合成数据构造 `Bar`，因此 clone 之后无需任何外部数据即可跑通。

跑真实回测需要一份本地行情副本，由数据湖的只读层重建：

| 产物 | 脚本 | 内容 |
| --- | --- | --- |
| `data/market/1d/{SH,SZ,IDX}/` | `scripts/build_plum_market_from_qdata.py` | 个股日线（OHLCV、复权因子、估值与 PIT 标记）与指数日线 |
| `data/market/etf_1d/` | `scripts/build_plum_etf_market_from_qdata.py` | ETF 日线，与个股副本隔离，互不污染标的枚举 |
| `data/registry/delisting_registry.json` | `scripts/build_delisting_registry.py` | 退市注册表：上市/退市日、最后交易日与原因 |

湖根目录由 `QDATA_ROOT` 解析，也可以写在 `.env` 里（见 `.env.example`），代码里不出现任何绝对路径。
重建脚本只读 `clean/` 层，不碰采集原始层：

```bash
export QDATA_ROOT=/path/to/data-lake
uv run python scripts/build_plum_market_from_qdata.py --dry-run   # 只统计，不写盘
uv run python scripts/build_plum_market_from_qdata.py --start 2020-01-01
```

## 目录结构

```text
plum/
├── src/plum/
│   ├── config/          配置：config.toml + 环境变量覆盖 + dataclass 校验
│   ├── rule/            交易制度：涨跌停、整手、费用、除权除息
│   ├── data/            Bar/Order schema、行情副本、退市注册表、数据湖只读
│   ├── factors/         因子基类、注册表、中性化、股票池、因子存储
│   ├── engine/
│   │   ├── backtest/        事件驱动引擎、撮合、账户、运行器
│   │   │   ├── scenarios/   涨跌停、费用、滑点、冲击、现金守卫
│   │   │   └── analysis/    绩效、归因、交叉验证、容量、诊断
│   │   ├── paper/           模拟交易：时钟、行情、券商
│   │   └── live/            实盘：网关、风控、对账、账本、通知
│   ├── strategy/        策略 Protocol 与示例策略（低估值、ETF 轮动、时序趋势）
│   └── signals/         择时信号适配器（均线、MACD、KDJ、布林带、海龟）
├── tests/               单元与集成测试，全部用合成数据
├── scripts/             数据湖 → 回测副本、退市注册表
├── docs/specs/          设计文档
├── main.py              CLI 入口
└── pyproject.toml
```

## 文档

- [配置层](docs/specs/项目设计/01_配置层.md)：TOML 默认值、环境变量覆盖与校验
- [规则层](docs/specs/项目设计/02_规则层.md)：涨跌停、整手、费用与除权除息
- [策略层](docs/specs/项目设计/06_策略层.md)：策略生命周期与接口
- [财务数据](docs/specs/项目设计/07_财务数据模块.md)：PIT 财务数据的来源、口径与落库方案

部分文档是早期设计草案，与现行实现有出入时以代码和测试为准。

## 参考项目与相关项目

同类引擎、数据源与调研对象。这张表只记「为什么看它」，不复制它们的结论；
详细调研记录在私有仓 `plum-alpha/docs`。

| 项目 | 关系 | 说明 |
| --- | --- | --- |
| [Microsoft Qlib](https://github.com/microsoft/qlib) | 同类引擎 · 对照 | 因子库与滚动回测的参照。不借它的数据格式：本仓按 A 股制度自己建模 |
| [VeighNa](https://github.com/vnpy/vnpy) | 同类引擎 · 对照 | 国内期货/股票执行端生态最完整的一套；AI-QTRD 在它之上叠 LLM 生成策略 |
| [Morgan Stanley AlphaLab](https://github.com/morganstanley/MSML/tree/main/projects/alpha-lab) | 研究流程 · 参考 | 自动研究的三阶段划分与「评测环境优先于 Agent 编排」的结论。本仓只借环境形状：提交契约 + 口径巡检 + 私有留出 |
| [RD-Agent](https://github.com/microsoft/RD-Agent) | 因子挖掘 · 参考 | Qlib 生态的自动因子与模型流水线，看的是它怎么把实验记成可比较的记录 |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | 多 Agent · 仅调研 | 分析师/交易员/风控角色分离。多角色编排对单人研究不划算，未落地 |
| [BaoStock](http://baostock.com/) | 数据源 | `plum.data.connectors` 保留兼容读取；正式采集与清洗在 `market-data` |
| [QMT / xtquant](https://dict.thinktrader.net/) | 执行端 | 实盘下单接口。客户端行为以实测为准，示例代码存档在 `plum-alpha/reference/qmt-demo` |

## 边界

这个仓库只放框架与示例策略。具体选股策略、参数、研究笔记与行情数据不在其中。

## 许可与免责

[MIT License](LICENSE)。

本项目仅供研究与学习，不构成任何投资建议。回测读数受数据质量、执行假设与样本区间影响，
历史表现不代表未来收益。使用本项目产生的全部风险由使用者自行承担。

版本 0.1.0，API 尚未冻结。
