"""圖表資料的測試：只放允許的欄位、數字正確、極端情況不會壞。"""
import json

import pandas as pd
import pytest

import charts
import wording

NEAR = pd.DataFrame({
    "代號": range(12), "路段": [f"範例路{i}" for i in "一二三四五六七八九"] + ["測試街"] * 3, "交易日": pd.to_datetime(["2026-05-17"] * 12),
    "坪數": [30.4] * 12, "屋齡": [12.6] * 12, "樓層": [5] * 12, "總樓層": [14] * 12, "總價": [1500.0] * 12, "房價": [1500.0] * 12,
    "單價": [50.04, 50.06, 52, 60, 41, 45, 48, 47, 46, 55, 58, 39]})
HOUSE = {"屋齡": 10.0, "坪數": 30.0, "單價": 49.96}


def spec(chart) -> dict:
    """把圖轉成最後送到瀏覽器的內容。"""
    return json.loads(chart.to_json())


def test_points_only_carry_public_rounded_fields():
    """圖上的成交只有路段、年月、坪數、屋齡、單價；坪數與屋齡取整，不能帶樓層、總價、完整日期和編號。"""
    points = charts.deal_points(NEAR)
    assert list(points.columns) == ["路段", "成交年月", "坪數", "屋齡", "單價"]
    assert points.iloc[0].tolist() == ["範例路一", "2026-05", 30, 13, 50.0]
    text = json.dumps(spec(charts.scatter_chart(charts.scatter_data(NEAR, HOUSE, "您的開價"), "您的開價", charts.DARK)), ensure_ascii=False)
    assert "2026-05-17" not in text and not any(f'"{w}"' in text for w in ("樓層", "總樓層", "總價", "房價", "代號", "交易日"))


def test_scatter_counts():
    """前 5 筆是最相似的，其餘是其他；您的開價剛好一點。"""
    data = charts.scatter_data(NEAR, HOUSE, "您的開價")
    assert data["類別"].value_counts().to_dict() == {charts.OTHER_NAME: 7, charts.NEAR_NAME: 5, "您的開價": 1}
    assert data.iloc[-1]["單價"] == 50.0 and data.iloc[-1]["屋齡"] == 10


@pytest.mark.parametrize("price", [1.0, 49.9, 400.0])
def test_position_chart_uses_the_table_numbers(price):
    """價格位置圖畫的數字要和數字表一樣；開價極低或極高時，所有東西都要在圖的範圍內。"""
    data = charts.position_data(price, 40.04, 60.06, 50.0, NEAR.head(5), "您的開價")
    chart = spec(charts.position_chart(data, "您的開價", charts.LIGHT))
    left, right = chart["layer"][0]["encoding"]["x"]["scale"]["domain"]
    assert data["單價"].between(left, right).all()
    drawn = {row["值"] for rows in chart["datasets"].values() for row in rows if "值" in row}
    assert set(data["單價"]) <= drawn
    texts = {row["字"] for rows in chart["datasets"].values() for row in rows if "字" in row}
    assert {f"您的開價 {price:.1f}", "估計中間值 50.0", "參考價格區間 40.0 至 60.1"} <= texts


def test_same_price_dots_do_not_hide_each_other():
    """單價幾乎相同的兩筆要錯開，五筆就要看得到五點。"""
    assert charts._stack([50.0, 50.1, 60.0, 50.05], 1.0) == [0, 1, 0, 2]
    data = charts.position_data(70, 40, 60, 50, NEAR.head(5).assign(單價=50.0), "您的開價")
    chart = spec(charts.position_chart(data, "您的開價", charts.LIGHT))
    dots = [(r["值"], r["高"]) for rows in chart["datasets"].values() for r in rows if r.get("項目") == charts.NEAR_NAME]
    assert len(dots) == len(set(dots)) == 5


def test_trend_has_two_separate_charts():
    """走勢與成交筆數是兩張圖，沒有雙縱軸；不足的季不畫中位數並註明原因。"""
    quarters = pd.date_range("2026-01-01", periods=4, freq="QS")
    rows = pd.DataFrame({"季": quarters, "中位數": [50.04, None, 52.0, 53.0], "筆數": [30, 5, 40, 25], "未登記完": [False, False, False, True]})
    data = charts.trend_data(rows)
    assert data["備註"].tolist() == ["—", "成交不足，不計算中位數", "—", "尚未登記完成"] and data["季別"].iloc[0] == "2026 年第 1 季"
    for chart in charts.trend_charts(data, charts.DARK):
        assert "resolve" not in spec(chart)
        assert len({json.dumps(layer["encoding"]["y"].get("field")) for layer in spec(chart)["layer"] if "y" in layer["encoding"]}) == 1


@pytest.mark.parametrize("now,before,want", [(101, 100, "增加 1.0%"), (97, 100, "減少 3.0%"), (100.01, 100, "持平"), (1, float("nan"), "")])
def test_change(now, before, want):
    assert wording.change(now, before) == want


def test_every_term_has_one_meaning():
    """名詞說明不能空白、不能重複，畫面會用到的對照表都要齊。"""
    assert len(set(wording.TERMS.values())) == len(wording.TERMS) == 5
    assert set(wording.GRADES) == {"準", "可以參考", "只能當線索", "資料太少", "沒有比較準", "範圍罩不住"}
