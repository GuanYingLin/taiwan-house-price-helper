"""估價、抓怪價、說明原因和驗證工具的測試。"""
import numpy as np
import pandas as pd
import pytest

import engine as e


def test_beats_median(toy, toy_model):
    """規律清楚的資料，模型一定要比中位數準。"""
    guess = np.exp(e.predict(toy_model, toy)["log估價"])
    assert np.median(e.pct_error(toy["單價"], guess)) < 0.6 * np.median(e.pct_error(toy["單價"], e.median_baseline(toy, toy)))


def test_does_not_see_itself(toy, toy_model):
    """把某一筆的價格改成 5 倍，它自己的估價不能跟著被拉高。"""
    changed = toy.copy()
    changed.loc[0, ["單價", "房價", "總價"]] *= 5
    before = e.predict(toy_model, toy.iloc[[0]])["log估價"].iloc[0]
    after = e.predict(e.fit(changed), changed.iloc[[0]])["log估價"].iloc[0]
    assert abs(after - before) < 0.02


def test_future_is_not_used(toy):
    """用舊資料建的模型，改掉新資料的價格，估價不能變。"""
    old, new = toy[toy["交易日"] < "2025-06-01"], toy[toy["交易日"] >= "2025-06-01"]
    model = e.fit(old)
    assert np.allclose(e.predict(model, new)["log估價"], e.predict(model, new.assign(單價=1.0, 房價=1.0, 總價=1.0))["log估價"])


def test_range_covers_ninety(toy, toy_model):
    scored = e.score(toy_model, toy)
    assert 0.88 <= scored["單價"].between(scored["下限"], scored["上限"]).mean() <= 0.92


@pytest.mark.parametrize("times,want", [(0.5, "偏低"), (1.0, ""), (2.0, "偏高")])
def test_flags_direction(toy, toy_model, times, want):
    row = toy.iloc[[5]].copy()
    est = float(np.exp(e.predict(toy_model, row)["log估價"].iloc[0]))
    row["單價"] = est * times
    assert e.score(toy_model, row)["怪價"].iloc[0] == want


def test_similar_five(toy, toy_model):
    """附的 5 筆要同區、同類型、不含自己，而且由最像排到最不像。"""
    near = e.similar(toy_model, toy.iloc[[3]])
    assert len(near) == 5 and set(near["行政區"]) == {toy.iloc[3]["行政區"]}
    assert toy.iloc[3]["代號"] not in set(near["代號"]) and near["不像程度"].is_monotonic_increasing


def test_breakdown_adds_up(toy, toy_model):
    """條件拆解一路乘下來，最後要等於估價。"""
    table = e.breakdown(toy_model, toy.iloc[[7]])
    est = float(np.exp(e.predict(toy_model, toy.iloc[[7]])["log估價"].iloc[0]))
    assert table["調整後單價"].iloc[-1] == pytest.approx(est)
    assert table["調整後單價"].iloc[0] * np.prod(1 + table["影響"].dropna()) == pytest.approx(est)


def odd_row(**changes):
    """做一筆估價 50、合理 40–60 的怪價，方便測原因。"""
    base = {"行政區": "甲區", "類型": "大樓", "有車位": False, "車位價": 0.0, "總價": 900.0, "房價": 900.0, "坪數": 30.0,
            "主建物坪": 19.5, "土地坪": 3.0, "單價": 30.0, "下限": 40.0, "上限": 60.0, "怪價": "偏低", "提示": "",
            "樓層": 5, "屋齡": 10.0, "等效筆數": 10.0}
    return pd.Series({**base, **changes})


NEAR = pd.DataFrame({"單價": [48.0, 50, 51, 52, 53], "主建物坪": [19.5] * 5, "坪數": [30.0] * 5, "土地坪": [3.0] * 5})
REF = e.Reference({"甲區": 200.0}, 200.0, {("甲區", "大樓"): {"坪數": (12.0, 60.0), "屋齡": (0.0, 45.0)}})


@pytest.mark.parametrize("changes,want", [
    ({}, None),
    ({"有車位": True, "車位價": 800.0, "總價": 1700.0}, "車位價格"),
    ({"主建物坪": 11.0}, "登記坪數"),
    ({"單價": 80.0, "房價": 2400.0, "怪價": "偏高", "提示": "有增建或加蓋"}, "官方備註"),
    ({"單價": 80.0, "房價": 2400.0, "怪價": "偏高", "樓層": 1}, "樓層"),
    ({"坪數": 100.0, "主建物坪": 65.0, "房價": 3000.0}, "坪數"),
    ({"屋齡": 60.0}, "屋齡"),
    ({"單價": 47.0, "下限": 49.0}, "鄰近行情"),
    ({"等效筆數": 0.5}, "相似成交太少")])
def test_reasons(changes, want):
    found = [name for name, _ in e.reasons(odd_row(**changes), NEAR, REF)]
    assert (found == []) if want is None else want in found


def test_fakes_are_reproducible(toy):
    """同一個種子每次造出一樣的 100 筆假怪價，對照組不能動過、也不能重複。"""
    fake, control = e.make_fakes(toy)
    again, _ = e.make_fakes(toy)
    assert len(fake) == len(control) == 100 and fake.equals(again)
    assert not set(fake["代號"]) & set(control["代號"])
    assert control["單價"].equals(toy.loc[control.index, "單價"])
    ratio = fake["單價"] / toy.loc[fake.index, "單價"]
    assert ratio[fake["假怪價"] == "總價少五成"].to_numpy() == pytest.approx(0.5)
    assert ratio[fake["假怪價"].str.startswith("坪數單位")].to_numpy() == pytest.approx(1 / e.SQM_PER_PING)


def test_auc():
    assert e.auc(np.array([3, 4]), np.array([1, 2])) == 1.0 and e.auc(np.array([1, 2]), np.array([1, 2])) == 0.5


HOUSE = {"行政區": "甲區", "類型": "大樓", "路段": "", "屋齡": 10, "坪數": 30, "樓層": 5, "總樓層": 14, "開價": 1350, "車位價": 0}


@pytest.mark.parametrize("price,want", [(500, "低於"), (1360, "範圍內"), (3000, "高於")])
def test_quote_position(toy_model, price, want):
    ans = e.quote(toy_model, {**HOUSE, "開價": price})
    assert ans["可以估"] and want in ans["位置"] and ans["下限"] < ans["估價"] < ans["上限"]


def test_quote_parking_is_removed(toy_model):
    """開價多 200 萬、車位也填 200 萬，單價要一樣。"""
    a, b = e.quote(toy_model, HOUSE), e.quote(toy_model, {**HOUSE, "開價": 1550, "車位價": 200})
    assert a["單價"] == pytest.approx(b["單價"])


def test_quote_refuses_thin_or_bad_input(toy_model):
    assert not e.quote(toy_model, {**HOUSE, "行政區": "沒資料區"})["可以估"]
    assert not e.quote(toy_model, {**HOUSE, "開價": 100, "車位價": 200})["可以估"]


def test_thin_zone_is_never_flagged(toy):
    """同區同類型不到 30 筆時，再離譜也不標怪價，找相似成交也不能當掉。"""
    lone = toy.iloc[[0]].assign(代號=9999, 行政區="丙區", 單價=1.0)
    trades = pd.concat([toy, lone], ignore_index=True)
    model = e.fit(trades)
    model = e.calibrate(model, trades, e.predict(model, trades))
    assert e.score(model, lone)["怪價"].iloc[0] == ""
    assert {"換算單價", "不像程度"} <= set(e.similar(model, lone).columns)


def test_quote_counts_lower_deals(toy_model):
    """開價超高時，最像的 40 筆都要比它低；超低時都要比它高。"""
    assert e.quote(toy_model, {**HOUSE, "開價": 30000})["比它低"] == 40
    assert e.quote(toy_model, {**HOUSE, "開價": 30})["比它低"] == 0
