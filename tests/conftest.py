"""測試共用的小資料：假的行政區和假成交，不碰真實檔案。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def toy():
    """造 1,200 筆規律清楚的成交：甲區每坪 50 萬、乙區 30 萬，越老越便宜。"""
    rng = np.random.default_rng(0)
    n = 1200
    zone = rng.choice(["甲區", "乙區"], n)
    age = rng.uniform(0, 40, n)
    ping = rng.uniform(15, 50, n)
    unit = np.where(zone == "甲區", 50, 30) * np.exp(-0.01 * age + rng.normal(0, 0.06, n))
    df = pd.DataFrame({
        "代號": np.arange(1, n + 1), "行政區": zone, "類型": "大樓", "路段": rng.choice(["一路", "二路", "三路"], n),
        "棟別": rng.integers(0, 60, n), "交易日": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 900, n), "D"),
        "屋齡": age, "坪數": ping, "主建物坪": ping * 0.65, "土地坪": ping * 0.1,
        "樓層": rng.integers(2, 12, n), "總樓層": 14, "有車位": False, "車位價": 0.0, "車位坪": 0.0,
        "提示": "", "特殊關係": False})
    df["單價"], df["房價"] = unit, unit * ping
    df["總價"] = df["房價"]
    return df


@pytest.fixture(scope="session")
def toy_model(toy):
    """用假成交建好模型並定出範圍。"""
    import engine as e
    model = e.fit(toy)
    return e.calibrate(model, toy, e.predict(model, toy))
