# A 股 ETF 周频轮动研究

用五只 A 股 ETF 的历史行情，比较等权、20 日动量、岭回归、随机森林和梯度提升树（GBDT）。研究覆盖从因子计算、按时间训练和验证，到模拟成交、核对费用和比较回测结果的流程。

[综合实验报告（PDF）](reports/etf-rotation-study/report.pdf) · [LaTeX 源码](reports/etf-rotation-study) · [原始样本外指标](evidence/test/metrics.csv) · [消融实验指标](evidence/ablation/test/metrics.csv)

## 主要结果

- **原始样本外检验。** 按每笔成交金额计 10 bp（0.10%），2025 年岭回归在原始四种策略中累计收益最高，为 **45.72%**。随机森林在零费率下领先等权 **8.79 个百分点**，在 25 bp 下落后 **4.98 个百分点**。
- **后续探索。** 2025 年完整 GBDT 的 10 bp 累计收益为 **36.02%**。去掉 60 日动量后升至 **47.57%**，累计双边换手从 **54.15 倍**降到 **45.24 倍**，最大回撤由 **15.29%** 加深到 **17.04%**。
- 按 10 bp 比较，2024 年最好的 GBDT 消融版本是去掉 20 日动量，2025 年是去掉 60 日动量。扩展实验复用了已经看过的区间，两年的结果仍需用新的留出数据验证。

## 原始实验的 2025 年样本外结果

| 策略 | 零成本累计收益 | 每笔扣 0.10% | 每笔扣 0.25% | 最大回撤（0.10%） |
|---|---:|---:|---:|---:|
| 五只等权 | 40.60% | 40.25% | 39.73% | 15.17% |
| 20 日动量 | 45.51% | 40.88% | 34.21% | 14.52% |
| 岭回归 | 48.86% | **45.72%** | 41.12% | 17.95% |
| 随机森林 | 49.39% | 43.35% | 34.74% | 17.57% |

随机森林相对等权的收益差从零成本时的 **+8.79 个百分点**，缩到 0.10% 费率时的 **+3.10 个百分点**，并在 0.25% 时转为 **−4.98 个百分点**。从首周建仓到期末平仓，随机森林累计双边换手为净值的 41.26 倍，等权约为 2.51 倍。五只等权的成分固定，另外三种策略会随每周排序更换持仓。 [周间持仓变动统计](evidence/test/turnover_by_strategy.csv) · [2 月 17 日随机森林调仓](evidence/test/random_forest_2025-02-17.csv)

![2025 年样本外净值曲线，按每笔成交金额收取 0.10%](evidence/test/nav.png)

## GBDT 与特征消融

完整 GBDT 沿用四个输入、训练样本、交易时点和成本档位。消融组固定相同超参数，分别去掉 20 日动量、60 日动量，或同时去掉两列。每组重新训练并在同一批周样本上比较。下表是按 10 bp 计费的累计收益。

| GBDT 版本 | 2024 验证期 | 2025 历史区间 |
|---|---:|---:|
| 完整四特征 | 15.14% | 36.02% |
| 去掉 20 日动量 | **32.26%** | 35.45% |
| 去掉 60 日动量 | 18.03% | **47.57%** |
| 同时去掉 20 日和 60 日动量 | 20.43% | 40.04% |

[GBDT 对照指标（2024）](evidence/gbdt/validation/metrics.csv) · [GBDT 对照指标（2025）](evidence/gbdt/test/metrics.csv) · [消融完整指标（2024）](evidence/ablation/validation/metrics.csv) · [消融完整指标（2025）](evidence/ablation/test/metrics.csv) · [逐周持仓（2024）](evidence/ablation/validation/holdings_10bps.csv) · [逐周持仓（2025）](evidence/ablation/test/holdings_10bps.csv)

## 实验协议

- 固定资产池为 159915、510300、510500、512100、588000。使用腾讯财经后复权日线。两处训练期缺档保留，涉及缺失特征或进出场价的训练周跳过。
- 每周最后一个交易日收盘后计算信号，在下周首个开盘模拟成交。模型标签为从该开盘到再下一周首个开盘的收益率。模型采用 5、20、60 日动量和 20 日每日收益率标准差，选预测前两名，各占 50%。
- 2021–2023 年训练并保留 134 个合格周，2024 年验证 50 周，2025 年样本外 51 周。费率按每笔买入或卖出金额收取。期初建仓、期末平仓；最大回撤按开盘净值估计。
- 固定资产池存在事后选择，结果针对这五只 ETF 和历史样本。成交假设包括以复权开盘价全额成交、份额可分割，模拟未计入额外滑点、容量或限价。回测指标用于研究比较。

## 复现

使用 Python 3.11。先用合成行情检查环境，再下载真实行情运行验证和测试。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe etf_lab.py validation --demo
.\.venv\Scripts\python.exe download_prices.py
.\.venv\Scripts\python.exe etf_lab.py validation
.\.venv\Scripts\python.exe etf_lab.py test
.\.venv\Scripts\python.exe etf_lab.py validation --include-gbdt
.\.venv\Scripts\python.exe etf_lab.py test --include-gbdt
.\.venv\Scripts\python.exe etf_lab.py validation --ablate-momentum
.\.venv\Scripts\python.exe etf_lab.py test --ablate-momentum
```

原始、GBDT 与消融结果分别写入 `results/history/`、`results/history_gbdt/` 和 `results/history_ablation/`，包括指标、净值、每周信号和成交账本。仓库的 `evidence/` 保存汇总指标、运行记录、原始实验净值图和成交复盘，以及消融版本的逐周持仓。运行指纹可核对 [行情来源记录](evidence/data_provenance.json) 与 [2025 运行记录](evidence/test/run.json)。原始行情由下载脚本写入本地 `data/`。


在 `reports/etf-rotation-study/` 运行 `latexmk -xelatex main.tex` 可重新编译综合报告。只安装了 XeLaTeX 时，连续运行两次 `xelatex main.tex` 即可生成带交叉引用的 PDF。
