"""ETF 周频轮动研究。日频行情，按周换仓，交易规则和模型使用同一个账本。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SYMBOLS = ("159915", "510300", "510500", "512100", "588000")
# 供应商在共同覆盖范围内的两个已核对缺档，仅发生在训练区间。
ALLOWED_GAPS = {(pd.Timestamp("2021-02-08"), "159915"), (pd.Timestamp("2022-09-02"), "512100")}
FEATURES = ["mom5", "mom20", "mom60", "vol20"]
PARTITIONS = {"validation": ("2024-01-01", "2024-12-31"), "test": ("2025-01-01", "2025-12-31")}
COSTS = (0, 10, 25)
BASELINES = ("equal_weight", "momentum20")
MODELS = ("ridge", "random_forest")
GBDT_PARAMS = {
    "loss": "squared_error",
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 20,
    "random_state": 42,
}
MOMENTUM_ABLATIONS = {
    "gbdt_without_mom20": ("mom20",),
    "gbdt_without_mom60": ("mom60",),
    "gbdt_without_mom20_mom60": ("mom20", "mom60"),
}


def read_prices(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(path, dtype={"symbol": str})
    required = {"date", "symbol", "open", "close"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="raise")
    if data["date"].isna().any() or data.duplicated(["date", "symbol"]).any():
        raise ValueError("Missing date or duplicate (date, symbol).")
    if set(data["symbol"]) != set(SYMBOLS):
        raise ValueError(f"Expected exactly {SYMBOLS}.")
    values = data[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Open and close must be finite and positive.")
    opens = data.pivot(index="date", columns="symbol", values="open").sort_index()
    closes = data.pivot(index="date", columns="symbol", values="close").sort_index()
    gaps = {(date, symbol) for date, row in opens.isna().iterrows() for symbol in row.index[row]}
    if gaps - ALLOWED_GAPS:
        raise ValueError(f"Unexpected missing prices: {sorted(gaps - ALLOWED_GAPS)}")
    return opens, closes


def build_panel(opens: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """D 收盘特征 → 下一交易周首日开盘 → 再下一交易周首日开盘。"""
    daily_returns = closes.pct_change(fill_method=None)
    features = {
        "mom5": closes.pct_change(5, fill_method=None),
        "mom20": closes.pct_change(20, fill_method=None),
        "mom60": closes.pct_change(60, fill_method=None),
        "vol20": daily_returns.rolling(20).std(),
    }
    sessions = opens.index
    weeks = sessions.to_period("W-FRI")
    firsts = np.flatnonzero(~weeks.duplicated())
    batches = []
    for entry, exit_ in zip(firsts[1:-1], firsts[2:]):
        signal = entry - 1
        batch = pd.DataFrame({name: value.iloc[signal] for name, value in features.items()})
        if batch[FEATURES].isna().any().any() or opens.iloc[[entry, exit_]].isna().any().any():
            continue
        batch["signal_date"] = sessions[signal]
        batch["entry_date"] = sessions[entry]
        batch["exit_date"] = sessions[exit_]
        batch["label"] = opens.iloc[exit_] / opens.iloc[entry] - 1
        batches.append(batch.reset_index())
    if not batches:
        raise ValueError("Insufficient complete sessions for a feature/label panel.")
    return pd.concat(batches, ignore_index=True)


def subset(panel: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    # 所有期间当周的信息和最终退出价均属于同一个区间。
    return panel.loc[(panel.signal_date >= start) & (panel.exit_date <= end)].copy()


def predictions(train: pd.DataFrame, evaluation: pd.DataFrame, *,
                include_gbdt: bool = False, ablate_momentum: bool = False) -> pd.DataFrame:
    if train.empty or evaluation.empty or train.exit_date.max() >= evaluation.signal_date.min():
        raise ValueError("Training labels must be observable before every evaluation signal.")
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
    forest = RandomForestRegressor(n_estimators=120, max_depth=4, min_samples_leaf=20,
                                   max_features=.75, random_state=42, n_jobs=2)
    models = [("ridge", ridge, FEATURES), ("random_forest", forest, FEATURES)]
    if include_gbdt or ablate_momentum:
        models.append(("gbdt", GradientBoostingRegressor(**GBDT_PARAMS), FEATURES))
    if ablate_momentum:
        for name, removed_features in MOMENTUM_ABLATIONS.items():
            retained_features = [feature for feature in FEATURES if feature not in removed_features]
            models.append((name, GradientBoostingRegressor(**GBDT_PARAMS), retained_features))
    scored = evaluation.copy()
    scored["momentum20"] = scored.mom20
    with threadpool_limits(limits=2):
        for name, model, features in models:
            model.fit(train[features], train.label)
            scored[name] = model.predict(evaluation[features])
    return scored


def weights_for(scored: pd.DataFrame, method: str) -> np.ndarray:
    if method == "equal_weight":
        return np.full(len(scored), 1 / len(scored))
    chosen = scored.sort_values([method, "symbol"], ascending=[False, True]).head(2).symbol
    return scored.symbol.isin(chosen).to_numpy(dtype=float) / len(chosen)


def rebalance(before: np.ndarray, cash: float, target: np.ndarray, fee: float):
    """用成交前名义金额和扣费后目标权重求实际成交金额。"""
    nav_before = cash + before.sum()
    if fee == 0:
        after = nav_before * target
    else:
        lo, hi = 0.0, nav_before
        for _ in range(45):
            mid = (lo + hi) / 2
            cost = fee * np.abs(mid * target - before).sum()
            if mid + cost > nav_before:
                hi = mid
            else:
                lo = mid
        after = lo * target
    trades = after - before
    final_cash = nav_before - after.sum() - fee * np.abs(trades).sum()
    return after, final_cash, trades


def simulate(opens: pd.DataFrame, scored: pd.DataFrame, method: str, bps: int):
    """在开盘估值与调仓。份额为复权单位，允许分数份额，现金不计息。"""
    fee = bps / 10_000
    by_date = {d: group.set_index("symbol").loc[list(SYMBOLS)].reset_index()
               for d, group in scored.groupby("entry_date")}
    end = scored.exit_date.max()
    calendar = opens.loc[min(by_date):end, list(SYMBOLS)]
    if calendar.isna().any().any():
        raise ValueError("Evaluation calendar contains a session without a reliable opening price.")
    units = np.zeros(len(SYMBOLS))
    cash = 1.0
    nav_log, trade_log = [], []
    for date, row in calendar.iterrows():
        prices = row.to_numpy(dtype=float)
        before = units * prices
        nav_before = float(cash + before.sum())
        if date in by_date or date == end:
            signal = by_date.get(date)
            target = weights_for(signal, method) if signal is not None else np.zeros_like(units)
            after, cash, trades = rebalance(before, cash, target, fee)
            units = after / prices
            cost = np.abs(trades) * fee
            nav_after = float(cash + after.sum())
            for i, symbol in enumerate(SYMBOLS):
                trade_log.append({"date": date, "signal_date": signal.signal_date.iloc[0] if signal is not None else pd.NaT,
                                  "event": "rebalance" if signal is not None else "liquidate",
                                  "symbol": symbol, "adjusted_open": prices[i], "before": before[i],
                                  "target_weight": target[i], "trade_value": trades[i], "cost": cost[i],
                                  "after": after[i], "nav_before": nav_before, "nav_after": nav_after})
        nav_log.append({"date": date, "nav": cash + float((units * prices).sum())})
    return pd.DataFrame(nav_log), pd.DataFrame(trade_log)


def performance(nav: pd.DataFrame, trades: pd.DataFrame) -> dict:
    values = np.r_[1.0, nav.nav.to_numpy()]
    returns = values[1:] / values[:-1] - 1
    vol = returns.std(ddof=1)
    return {
        "return": values[-1] - 1,
        "max_drawdown": (values / np.maximum.accumulate(values) - 1).min(),
        "annual_volatility": vol * np.sqrt(252),
        "annual_sharpe_rf0": returns.mean() / vol * np.sqrt(252) if vol else np.nan,
        "total_traded_over_nav": (trades.trade_value.abs() / trades.nav_before).sum(),
        "cost_over_initial_nav": trades.cost.sum(),
    }


def rank_ic(scored: pd.DataFrame, score: str) -> pd.Series:
    # 先在同一信号日对五只 ETF 排序，再计算排名相关。常数周没有定义。
    correlations = {}
    for date, group in scored.groupby("signal_date"):
        x, y = group[score].rank(), group.label.rank()
        if x.nunique() > 1 and y.nunique() > 1:
            correlations[date] = x.corr(y)
    return pd.Series(correlations, dtype=float, name="rank_ic").rename_axis("signal_date")


def run(path: Path, output: Path, group: str, synthetic: bool, *,
        include_gbdt: bool = False, ablate_momentum: bool = False):
    if not synthetic:
        marker = path.with_suffix(".json")
        if not marker.exists():
            raise ValueError("Real prices require a provenance JSON next to the CSV.")
        provenance = json.loads(marker.read_text(encoding="utf-8"))
        if provenance["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Data changed after the provenance record was written.")
    opens, closes = read_prices(path)
    if not synthetic and (opens.index.min() > pd.Timestamp("2021-01-08")
                          or opens.index.max() < pd.Timestamp("2025-12-27")
                          or any(n < 225 for n in opens.groupby(opens.index.year).size().loc[2021:2025])):
        raise ValueError("Real data must cover the locked 2021–2025 study window.")
    panel = build_panel(opens, closes)
    train = subset(panel, "2021-01-01", "2023-12-31")
    scored = predictions(train, subset(panel, *PARTITIONS[group]),
                         include_gbdt=include_gbdt, ablate_momentum=ablate_momentum)
    if scored.entry_date.nunique() < 40 or train.entry_date.nunique() < 120:
        raise ValueError("Insufficient eligible training or evaluation weeks.")
    output.mkdir(parents=True, exist_ok=True)
    methods = (*BASELINES, *MODELS)
    if include_gbdt or ablate_momentum:
        methods += ("gbdt",)
    if ablate_momentum:
        methods += tuple(MOMENTUM_ABLATIONS)
    metrics = []
    for method in methods:
        ic = rank_ic(scored, method) if method != "equal_weight" else pd.Series(dtype=float)
        for bps in COSTS:
            nav, trades = simulate(opens, scored, method, bps)
            metrics.append({"method": method, "cost_bps": bps,
                            "mean_rank_ic": ic.mean(), "rank_ic_weeks": len(ic),
                            **performance(nav, trades)})
            if bps == 10:
                nav.to_csv(output / f"{method}_nav.csv", index=False)
                trades.to_csv(output / f"{method}_ledger.csv", index=False)
                if not ic.empty:
                    ic.to_csv(output / f"{method}_rank_ic.csv")
    result = pd.DataFrame(metrics)
    result.to_csv(output / "metrics.csv", index=False)
    scored.to_csv(output / "signal_panel.csv", index=False)
    meta = {"dataset": "SYNTHETIC" if synthetic else "historical",
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "training_last_exit": str(train.exit_date.max().date()),
            "scored_first_signal": str(scored.signal_date.min().date()),
            "scored_last_exit": str(scored.exit_date.max().date()),
            "train_weeks": int(train.entry_date.nunique()),
            "scored_weeks": int(scored.entry_date.nunique()), "split": group}
    if include_gbdt or ablate_momentum:
        meta["gbdt_params"] = GBDT_PARAMS
        if not synthetic:
            meta["comparison"] = "Exploratory comparison added after reviewing the original 2025 results."
    if ablate_momentum:
        meta["ablation_removed_features"] = {"gbdt": (), **MOMENTUM_ABLATIONS}
        meta["ablation_sample_policy"] = "Keep the same complete feature panel for all variants."
    (output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    make_plot(output, group, synthetic, methods=methods)
    return result


def make_plot(output: Path, group: str, synthetic: bool, *, methods=(*BASELINES, *MODELS)):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for method in methods:
        values = pd.read_csv(output / f"{method}_nav.csv", parse_dates=["date"])
        ax.plot(values.date, values.nav, label=method, linewidth=1.4)
    label = "Synthetic demo" if synthetic else "A-share ETF study"
    ax.set(title=f"{label} | {group} | 10 bps per traded amount", ylabel="NAV (start = 1)")
    ax.legend()
    ax.grid(alpha=.15)
    fig.savefig(output / "nav.png", dpi=140)


def write_demo(path: Path):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2021-01-01", "2025-12-31")
    shared = rng.normal(0, .008, (len(dates), 1))
    unique = rng.normal(0, .009, (len(dates), len(SYMBOLS)))
    close = np.exp(np.cumsum(shared + unique, axis=0))
    open_ = close * np.exp(rng.normal(0, .003, close.shape))
    market = pd.DataFrame({"date": np.repeat(dates, len(SYMBOLS)),
                           "symbol": np.tile(SYMBOLS, len(dates)),
                           "open": open_.ravel(), "close": close.ravel()})
    path.parent.mkdir(exist_ok=True, parents=True)
    market.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=PARTITIONS)
    parser.add_argument("--demo", action="store_true", help="Run visibly labeled synthetic data.")
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--include-gbdt", action="store_true", help="Add GBDT and use a separate output directory.")
    experiments.add_argument("--ablate-momentum", action="store_true", help="Compare full GBDT with reduced momentum inputs.")
    args = parser.parse_args()
    mode = "demo" if args.demo else "history"
    root = Path(__file__).resolve().parent
    path = root / "data" / f"{mode}.csv"
    if args.demo:
        write_demo(path)
    if args.ablate_momentum:
        output_mode = f"{mode}_ablation"
    elif args.include_gbdt:
        output_mode = f"{mode}_gbdt"
    else:
        output_mode = mode
    output = root / "results" / output_mode / args.split
    metrics = run(path, output, args.split, args.demo,
                  include_gbdt=args.include_gbdt, ablate_momentum=args.ablate_momentum)
    print(metrics.to_string(index=False, float_format=lambda n: f"{n:.4f}"))


if __name__ == "__main__":
    main()
