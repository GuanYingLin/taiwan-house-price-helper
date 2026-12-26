"""走勢、過關規則和年份切法的測試。"""
import numpy as np
import pandas as pd
import pytest

import engine as e

END = pd.Timestamp("2026-12-10")


def deals(*groups):
    """造幾批成交：每批是（日期, 單價清單）。"""
    rows = [{"行政區": "甲區", "類型": "大樓", "交易日": pd.Timestamp(day), "單價": p} for day, prices in groups for p in prices]
    return pd.DataFrame(rows)


def pick(table, day, zone="甲區"):
    """取出某一季那一列。"""
    return table[(table["行政區"] == zone) & (table["季"] == pd.Timestamp(day))].iloc[0]


def test_quarter_median_and_count():
    """一季 21 筆，單價 1 到 21，中位數是 11；整個縣市那一列也要算到。"""
    table = e.trend(deals(("2024-05-05", range(1, 22))), END)
    for zone in ("甲區", e.WHOLE):
        row = pick(table, "2024-04-01", zone)
        assert row["中位數"] == 11 and row["筆數"] == 21 and not row["未登記完"]


def test_few_deals_are_not_drawn():
    """不到 20 筆只留筆數；完全沒有成交的季筆數是 0，也要佔一格，線才會斷開。"""
    table = e.trend(deals(("2024-05-05", range(19)), ("2024-08-05", range(20))), END)
    assert np.isnan(pick(table, "2024-04-01")["中位數"]) and pick(table, "2024-04-01")["筆數"] == 19
    assert pick(table, "2024-07-01")["中位數"] == 9.5
    assert pick(table, "2016-01-01")["筆數"] == 0


@pytest.mark.parametrize("end,marked", [
    ("2026-12-10", ["2026-10-01"]), ("2026-11-20", ["2026-07-01", "2026-10-01"]), ("2027-01-10", ["2026-10-01", "2027-01-01"])])
def test_last_two_months_are_marked(end, marked):
    """某季只要碰到最近兩個月，就要標還沒登記完。"""
    table = e.trend(deals(("2024-05-05", range(30))), pd.Timestamp(end))
    got = table[(table["行政區"] == "甲區") & table["未登記完"]]["季"]
    assert got.dt.strftime("%Y-%m-%d").tolist() == marked


def test_starts_in_2016():
    assert e.trend(deals(("2024-05-05", range(30))), END)["季"].min() == pd.Timestamp("2016-01-01")


def result(n=500, ours=0.08, gap=0.02, gap12=0.02, hit=0.9):
    """造一份測試結果。"""
    return {"筆數": n, "採用版": {"模型誤差": ours, "差距下限": gap}, "對近12月中位數": {"差距下限": gap12}, "合理範圍命中率": hit}


@pytest.mark.parametrize("change,opened,level", [
    ({}, True, "準"), ({"ours": 0.12}, True, "可以參考"), ({"ours": 0.2}, True, "只能當線索"),
    ({"n": 99}, False, "資料太少"), ({"gap": 0.0}, False, "沒有比較準"), ({"gap12": -0.01}, False, "沒有比較準"),
    ({"hit": 0.79}, False, "範圍罩不住")])
def test_judge(change, opened, level):
    """過關標準的四個條件，每一個沒過都要擋下來。"""
    got = e.judge(result(**change))
    assert got["開放"] is opened and got["程度"] == level and (opened or got["原因"])


@pytest.mark.parametrize("hit,word", [(0.82, "偏窄"), (0.90, ""), (0.97, "偏寬")])
def test_judge_warns_about_range(hit, word):
    got = e.judge(result(hit=hit))
    assert got["開放"] and (word in got["原因"] if word else got["原因"] == "")


def test_window():
    """近 3 年就是切點往前 36 個月；0 代表 2016 年起。"""
    cut = pd.Timestamp("2026-01-01")
    assert e.window_start(cut, 3) == pd.Timestamp("2023-01-01") and e.window_start(cut, 0) == e.TREND_START


def test_era_has_no_overlap(toy):
    """建模和測試的成交不能重疊，也不能漏。"""
    import build as b
    cut = pd.Timestamp("2025-06-01")
    old, new = b.era(toy, cut, e.TREND_START), b.era(toy, None, cut)
    assert not set(old["代號"]) & set(new["代號"]) and len(old) + len(new) == len(toy)
    assert old["交易日"].max() < cut <= new["交易日"].min()


def test_start_day_does_not_leak(toy):
    """起算日換了，同一批資料的估價只會有很小的差別。"""
    a = e.predict(e.fit(toy, start="2024-01-01"), toy)["log估價"]
    b = e.predict(e.fit(toy, start="2023-01-01"), toy)["log估價"]
    assert np.abs(a - b).max() < 0.05
