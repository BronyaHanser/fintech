"""日终相对有效价差的局部复现。默认必须明确选择数据来源。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEY = ["date", "code"]
FIELDS = ["open", "high", "low", "close", "volume", "amount"]
A = ["log_" + field for field in FIELDS] + ["ret", "overnight", "volatility"]
EXTRA = ["roll_bp", "amihud"]
TARGET = "res_bp"


def load_csv(path, fields):
    frame = pd.read_csv(path, dtype={"code": str}, encoding="utf-8-sig")
    missing = set(fields) - set(frame)
    if missing:
        raise ValueError(f"{path} 缺字段 {missing}")
    if "code" in fields:
        frame["code"] = frame.code.str.strip()
        if frame.code.fillna("").eq("").any():
            raise ValueError(f"{path} 股票代码缺失")
    for col in set(fields) - {"code", "date", "ts"}:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    return frame[fields].copy()


def features(folder):
    dates = load_csv(folder / "calendar.csv", ["date"]).date
    dates = pd.to_datetime(dates.astype(str), format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("交易日历含缺失或重复日期")
    daily = load_csv(folder / "daily.csv", KEY + FIELDS + ["adj_factor"])
    daily["date"] = pd.to_datetime(daily.date.astype(str), format="%Y-%m-%d")
    if daily.duplicated(KEY).any() or not daily.date.isin(dates).all():
        raise ValueError("日线主键重复或日期不在日历中")
    blocks = []
    for code, group in daily.groupby("code"):
        x = group.set_index("date").reindex(dates.sort_values()).copy()
        x["code"] = code
        raw = x[FIELDS + ["adj_factor"]]
        valid = np.isfinite(raw).all(axis=1) & raw.gt(0).all(axis=1)
        valid &= x.high.ge(x[["open", "close", "low"]].max(axis=1))
        valid &= x.low.le(x[["open", "close"]].min(axis=1))
        x.loc[~valid, raw.columns] = np.nan
        for field in FIELDS:
            x["log_" + field] = np.log(x[field])
        adjusted = x.close * x.adj_factor
        x["ret"] = adjusted.pct_change(fill_method=None)
        x["overnight"] = x.open * x.adj_factor / adjusted.shift() - 1
        x["volatility"] = x.ret.rolling(20).std()
        # 20 个对数价格变动仅有 19 对相邻变动，避免读取 t-21。
        delta = np.log(adjusted).diff()
        cov = delta.rolling(19).cov(delta.shift())
        x["roll_bp"] = 20000 * np.sqrt((-cov).clip(lower=0))
        x["amihud"] = (x.ret.abs() / (x.amount / 1e6)).rolling(20).mean()
        complete = valid.rolling(21).sum().eq(21)
        blocks.append(x.loc[complete, ["code"] + A + EXTRA].reset_index())
    if not blocks:
        raise ValueError("日频数据为空")
    return pd.concat(blocks, ignore_index=True).dropna()


def session(frame):
    ts = pd.to_datetime(frame.ts, format="ISO8601", errors="raise")
    if ts.isna().any() or ts.dt.tz is not None:
        raise ValueError("请提供无时区的北京时间，时间戳不能为空")
    frame = frame.copy()
    frame["ts"] = ts
    frame["date"] = ts.dt.normalize()
    minute = ts.dt.hour * 60 + ts.dt.minute
    am = minute.between(570, 689)
    pm = minute.between(780, 896)
    frame["period"] = np.where(am, "am", "pm")
    return frame[am | pm].sort_values("ts", kind="stable")


def make_labels(trades, quotes, tolerance=6):
    t, q = session(trades), session(quotes)
    if q.duplicated(["code", "ts"]).any():
        raise ValueError("同股同一时刻有多个报价，请按事件序号保留该时刻最后状态")
    t = t[np.isfinite(t[["price", "size"]]).all(axis=1) & (t.price > 0) & (t["size"] > 0)]
    q = q.rename(columns={"ts": "quote_ts"})
    # 先匹配再检查盘口，避免跳过无效报价后回填旧盘口。
    z = pd.merge_asof(t, q, left_on="ts", right_on="quote_ts",
                      by=KEY + ["period"], direction="backward",
                      allow_exact_matches=False, tolerance=pd.Timedelta(seconds=tolerance))
    ok = np.isfinite(z[["ask", "bid"]]).all(axis=1) & (z.ask > z.bid) & (z.bid > 0)
    mid = ((z.bid + z.ask) / 2).where(ok)
    z["used"] = z["size"].where(ok, 0)
    z["weighted"] = 20000 * (z.price - mid).abs() / mid * z.used
    z["matched"] = ok.astype(int)
    out = z.groupby(KEY).agg(trades=("size", "size"), matched=("matched", "sum"),
                             shares=("size", "sum"), used=("used", "sum"),
                             weighted=("weighted", "sum")).reset_index()
    out["match_rate"] = out.matched / out.trades
    out["coverage"] = out.used / out.shares
    out[TARGET] = out.pop("weighted") / out.used.replace(0, np.nan)
    return out


def real_labels(folder, tolerance):
    # 单对文件或按交易日分文件，避免同时加载整个样本的逐笔数据。
    names = ["trades.csv"] if (folder / "trades.csv").exists() else sorted(
        p.name for p in folder.glob("trades_*.csv"))
    if not names:
        raise ValueError("缺少 trades.csv 或 trades_日期.csv")
    if names == ["trades.csv"] and list(folder.glob("trades_*.csv")):
        raise ValueError("单文件和按日文件只能选一种")
    blocks = []
    for name in names:
        t = load_csv(folder / name, ["code", "ts", "price", "size"])
        q = load_csv(folder / name.replace("trades", "quotes"), ["code", "ts", "bid", "ask"])
        blocks.append(make_labels(t, q, tolerance))
    result = pd.concat(blocks, ignore_index=True)
    if result.duplicated(KEY).any():
        raise ValueError("同一股票日跨多个文件，请合并后匹配")
    return result


def fit(panel):
    panel = panel.sort_values(KEY).copy()
    dates = panel.date.unique()
    if len(dates) < 10:
        raise ValueError("有效交易日不足 10 天，请检查预热期、日期、代码和报价覆盖率")
    cut1, cut2 = int(len(dates) * .6), int(len(dates) * .8)
    panel["split"] = np.select([panel.date < dates[cut1], panel.date < dates[cut2]],
                               ["train", "validation"], default="test")
    train = panel[panel.split == "train"]
    if len(train) <= len(A + EXTRA) + 1:
        raise ValueError("训练观测太少")
    pred = panel.loc[panel.split != "train", KEY + ["split", TARGET]].copy()
    pred["median"] = train[TARGET].median()
    for name, cols in {"A": A, "A_Roll_Amihud": A + EXTRA}.items():
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(train[cols], train[TARGET])
        pred[name] = model.predict(panel.loc[pred.index, cols])
    records = []
    for (split, day), g in pred.groupby(["split", "date"]):
        for name in ["median", "A", "A_Roll_Amihud"]:
            y, est = g[TARGET], g[name]
            usable = len(g) >= 3 and y.nunique() > 1 and est.nunique() > 1
            records.append(dict(split=split, date=day, model=name, n=len(g),
                                mae_bp=(est-y).abs().mean(),
                                pearson=y.corr(est) if usable else np.nan,
                                spearman=y.rank().corr(est.rank()) if usable else np.nan))
    daily = pd.DataFrame(records)
    rows = []
    for (split, name), g in daily.groupby(["split", "model"]):
        rows.append(dict(split=split, model=name, days=len(g), n=g.n.sum(),
                         mae_bp=np.average(g.mae_bp, weights=g.n),
                         pearson=g.pearson.mean(), spearman=g.spearman.mean(),
                         corr_days=g.pearson.count()))
    gains = []
    for split, g in daily.groupby("split"):
        a = g[g.model == "A"].set_index("date")
        b = g[g.model == "A_Roll_Amihud"].set_index("date")
        diff = b.pearson - a.pearson
        gains.append(dict(split=split, mae_reduction_bp=np.average(a.mae_bp-b.mae_bp, weights=a.n),
                          pearson_gain=diff.mean(), spearman_gain=(b.spearman-a.spearman).mean(),
                          paired_corr_days=diff.count()))
    return dict(panel=panel, predictions=pred, daily_metrics=daily,
                metrics=pd.DataFrame(rows), gains=pd.DataFrame(gains))


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data", type=Path)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--min-coverage", type=float, default=.8)
    parser.add_argument("--min-trades", type=int, default=10)
    args = parser.parse_args()
    if not (0 <= args.min_coverage <= 1 and args.seconds > 0 and args.min_trades > 0):
        parser.error("检查覆盖率、匹配秒数和最低成交笔数")
    root = Path(__file__).resolve().parent
    if args.demo:
        from demo import generate
        folder = root / "synthetic_input"
        generate(folder)
        print("SYNTHETIC DEMO ONLY")
    else:
        folder = args.data
    out = root / ("results_demo" if args.demo else "results_real")
    out.mkdir(exist_ok=True)
    x = features(folder)
    labels = real_labels(folder, args.seconds)
    labels["pass_quality"] = (labels.coverage >= args.min_coverage) & (labels.matched >= args.min_trades)
    audit = labels.merge(x[KEY], how="outer", on=KEY, indicator="source", validate="1:1")
    audit.to_csv(out / "labels_audit.csv", index=False)
    sample = labels[labels.pass_quality].merge(x, on=KEY, validate="1:1")
    tables = fit(sample)
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    print(tables["panel"].groupby("split").agg(days=("date","nunique"), stocks=("code","nunique"),
                                                observations=("code","size")))
    print(tables["metrics"].to_string(index=False))
    print(tables["gains"].to_string(index=False))


if __name__ == "__main__":
    main()
