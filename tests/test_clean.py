"""清洗規則的測試：讀欄位、換單位、每一步刪對筆數。"""
import pandas as pd
import pytest

import engine as e

GOOD = {
    "鄉鎮市區": "板橋區", "交易標的": "房地(土地+建物)+車位", "土地位置建物門牌": "新北市板橋區範例路一段１２３號５樓",
    "土地移轉總面積平方公尺": "10", "交易年月日": "1130512", "交易筆棟數": "土地1建物1車位1", "移轉層次": "五層，陽台",
    "總樓層數": "十四層", "建物型態": "住宅大樓(11層含以上有電梯)", "主要用途": "住家用", "建築完成年月": "0930512",
    "建物移轉總面積平方公尺": "132.2314", "總價元": "17000000", "車位類別": "坡道平面",
    "車位移轉總面積平方公尺": "33.05785", "車位總價元": "2000000", "備註": None, "編號": "A1", "主建物面積": "60", "檔案": "113S2"}


def raw(*changes):
    """用一筆正常成交當底，改幾個欄位，做出要測的原始資料。"""
    return pd.DataFrame([{**GOOD, "編號": f"A{i}", "土地位置建物門牌": f"新北市板橋區範例路一段{i + 1}號5樓", **c}
                         for i, c in enumerate(changes)])


def dropped(log, step):
    """查某一步刪了幾筆。"""
    return int(log.loc[log["步驟"].str.startswith(step), "刪掉幾筆"].sum())


@pytest.mark.parametrize("text,want", [("五", 5), ("十", 10), ("十四", 14), ("二十三", 23), ("一百零一", 101), ("騎樓", None)])
def test_cn_number(text, want):
    assert e.cn_number(text) == want


@pytest.mark.parametrize("text,want", [("四層，陽台", [4]), ("一層，二層", [1, 2]), ("地下一層", [-1]), ("全", []), (None, [])])
def test_floors(text, want):
    assert e.floors_of(text) == want


@pytest.mark.parametrize("text,want", [("1130512", "2024-05-12"), ("0680921", "1979-09-21"), ("1130230", None), ("亂填", None)])
def test_roc_date(text, want):
    got = e.roc_date(text)
    assert pd.isna(got) if want is None else got == pd.Timestamp(want)


# 測試用的地址都是編的：路名用「範例」「測試」，官方資料裡查不到
@pytest.mark.parametrize("address,district,road", [
    ("新北市板橋區範例路一段１２３號５樓", "板橋區", "範例路一段"),
    ("新北市八里區範例路2段5號", "八里區", "範例路二段"),
    ("新北市新店市測試路１５３巷９號", "新店區", "測試路"),
    ("新北市萬里區範例里測試路１０號", "萬里區", "測試路"),
    ("新北市三芝區範例坑１５號", "三芝區", "範例坑")])
def test_road_only(address, district, road):
    got, _ = e.split_address(address, district)
    assert got == road and not any(c.isdigit() for c in got)


@pytest.mark.parametrize("city,address,district,road", [
    ("臺北市", "台北市大安區範例東路二段１１巷３號", "大安區", "範例東路二段"),
    ("臺中市", "臺中市東區東範例路５號", "東區", "東範例路"),
    ("臺中市", "臺中縣豐原市範例路５號", "豐原區", "範例路"),
    ("嘉義市", "嘉義市嘉義巿範例路１２３號９樓１", "嘉義市", "範例路"),
    ("嘉義市", "嘉義市嘉義市範例里１７鄰測試街１２３巷１６號", "嘉義市", "測試街"),
    ("新竹市", "新竹市範例路１２３巷８７號", "新竹市", "範例路"),
    ("花蓮縣", "花蓮縣吉安鄉範例村測試路123巷20號", "吉安鄉", "測試路"),
    ("臺東縣", "臺東縣臺東巿範例北路１２３號", "臺東市", "範例北路"),
    ("高雄市", "高雄市路竹區路範五路５號", "路竹區", "路範五路"),
    ("臺中市", "臺中市西屯區範例巷測試一弄５號", "西屯區", "範例巷"),
    ("金門縣", "金門縣金湖鎮範例後１２３號", "金湖鎮", "範例後")])
def test_road_in_other_cities(city, address, district, road):
    """各縣市的舊縣名、村里鄰、相似字都要拿掉，只留路名。"""
    assert e.split_address(address, district, city)[0] == road


def test_same_name():
    """台／臺、形似的「巿」、官方檔的亂碼都要變成同一個名字。"""
    assert e.same_name("台東巿") == "臺東市" and e.same_name("金\x1bfa4b鄉") == "金峰鄉"


def test_old_column_name(tmp_path):
    """早年的檔案欄名多了括號，讀進來要對得上，而且只讀那個縣市。"""
    for code, city_price in (("A", "1"), ("F", "2")):
        row = pd.DataFrame([{**GOOD, "總價元": city_price}]).rename(columns={"車位移轉總面積平方公尺": "車位移轉總面積(平方公尺)"})
        (tmp_path / "105S1").mkdir(exist_ok=True)
        row.to_csv(tmp_path / "105S1" / f"{code}_lvr_land_A.csv.gz", index=False)
    got = e.load_raw("臺北市", tmp_path)
    assert got["車位移轉總面積平方公尺"].notna().all() and got["總價元"].tolist() == ["1"]


def test_parking_and_ping():
    """132.2314 平方公尺扣掉 33.05785 的車位 = 30 坪；1700 萬扣車位 200 萬 = 1500 萬，每坪 50 萬。"""
    df, _ = e.clean(raw({}))
    row = df.iloc[0]
    assert row["坪數"] == pytest.approx(30, abs=1e-3)
    assert row["房價"] == 1500 and row["單價"] == pytest.approx(50, abs=1e-2)
    assert row["屋齡"] == pytest.approx(20, abs=0.02) and row["樓層"] == 5 and row["總樓層"] == 14


@pytest.mark.parametrize("change,step", [
    ({"鄉鎮市區": None}, "1b"), ({"交易標的": "土地"}, "2."), ({"交易年月日": "1041231", "建築完成年月": "0930512"}, "3."), ({"編號": "A0"}, "4a"),
    ({"土地位置建物門牌": "新北市板橋區範例路一段1號5樓"}, "4b"),
    ({"建物型態": "廠辦"}, "5."), ({"主要用途": "商業用"}, "6."), ({"交易筆棟數": "土地1建物2車位1"}, "7."),
    ({"建築完成年月": "1140101"}, "8."), ({"建築完成年月": None}, "9."), ({"車位總價元": "0"}, "10."),
    ({"總價元": "2000000"}, "11."), ({"建物移轉總面積平方公尺": "40"}, "11b"), ({"移轉層次": "一層，二層"}, "12."),
    ({"備註": "急買急賣"}, "13.")])
def test_each_step(change, step):
    """第二筆只有一個地方不合格，要剛好在那一步被刪掉。"""
    df, log = e.clean(raw({}, change))
    assert dropped(log, step) == 1 and len(df) == 1


def test_log_adds_up():
    """紀錄簿的刪除筆數加起來，要等於原始筆數減掉最後剩下的。"""
    df, log = e.clean(raw({}, {"交易標的": "土地"}, {"備註": "親友、員工、共有人或其他特殊關係間之交易", "總價元": "9000000"}))
    assert log["刪掉幾筆"].sum() == 3 - (~df["特殊關係"]).sum()
    assert df["特殊關係"].sum() == 1


def test_odd_price_is_kept():
    """單價離譜的成交不可以在清洗時被刪掉。"""
    df, _ = e.clean(raw({}, {"總價元": "300000000", "編號": "B"}, {"總價元": "2100000", "編號": "C"}))
    assert len(df) == 3


def test_nothing_left_does_not_crash():
    """全部都被刪光時，也要正常回傳空表格。"""
    df, log = e.clean(raw({"主要用途": "商業用"}))
    assert df.empty and log["剩下幾筆"].iloc[-1] == 0


def test_common_notes_are_hints():
    """增建、裝潢這種常見備註不刪，只當提示。"""
    df, _ = e.clean(raw({"備註": "頂樓加蓋；含裝潢費"}))
    assert df.iloc[0]["提示"] == "有增建或加蓋、含裝潢"


def test_no_full_address():
    """清洗後的資料不可以留下門牌、備註原文或官方編號。"""
    df, _ = e.clean(raw({}))
    assert not {"土地位置建物門牌", "備註", "編號"} & set(df.columns)
