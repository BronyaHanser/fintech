"""合成行情只用于检查程序，不对应真实股票、交易日或市场规律。"""
import numpy as np
import pandas as pd


def generate(folder):
    rng = np.random.default_rng(2026)
    folder.mkdir(exist_ok=True)
    days = pd.bdate_range("2024-01-02", periods=140)
    pd.DataFrame({"date": days}).to_csv(folder / "calendar.csv", index=False)
    codes = [f"SIM{i:03}" for i in range(40)]
    daily = pd.MultiIndex.from_product([codes, days], names=["code", "date"]).to_frame(index=False)
    daily["open"] = np.repeat(rng.uniform(8, 50, len(codes)), len(days)) * np.exp(
        pd.Series(rng.normal(0, .012, len(daily))).groupby(daily.code).cumsum())
    ticks = daily.loc[daily.date >= days[20]].reset_index(drop=True)
    ticks = ticks.loc[ticks.index.repeat(24)].reset_index(drop=True)
    k = np.arange(len(ticks)) % 24
    time = ticks.date + pd.to_timedelta(571 + k * 4 + (k >= 12) * 162, unit="min")
    bid = (ticks.open * (1 + rng.normal(0, .008, len(ticks)))).round(2)
    ask = (bid + .01 * rng.integers(1, 5, len(ticks))).round(2)
    quotes = pd.DataFrame(dict(code=ticks.code, ts=time, bid=bid, ask=ask))
    trades = pd.DataFrame(dict(code=ticks.code, ts=time + pd.to_timedelta(
        rng.choice([1, 2, 3, 8], len(ticks), p=[.4, .3, .27, .03]), unit="s"),
        price=np.where(rng.random(len(ticks)) < .5, bid, ask),
        size=100 * rng.integers(1, 60, len(ticks))))
    quotes.to_csv(folder / "quotes.csv", index=False)
    trades.to_csv(folder / "trades.csv", index=False)
    trades["date"] = ticks.date
    trades["value"] = trades.price * trades["size"]
    agg = trades.groupby(["code", "date"]).agg(high=("price", "max"), low=("price", "min"),
        close=("price", "last"), volume=("size", "sum"), amount=("value", "sum"))
    daily = daily.join(agg, on=["code", "date"])
    daily["close"] = daily.close.fillna(daily.open * (1 + rng.normal(0, .01, len(daily))))
    daily["high"] = daily[["high", "open", "close"]].max(axis=1)
    daily["low"] = daily[["low", "open", "close"]].min(axis=1)
    daily["volume"] = daily.volume.fillna(70000)
    daily["amount"] = daily.amount.fillna(daily.close * daily.volume)
    daily["adj_factor"] = 1
    daily.to_csv(folder / "daily.csv", index=False)
