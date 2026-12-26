"""網頁的測試：像第一次用的人一樣填表、看答案；22 縣市都打得開、不露門牌、不說不該說的話。需要先跑完 build.py。"""
import ast
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

import charts
import engine as e
import wording

ROOT = Path(__file__).resolve().parents[1]
INDEX = e.PROCESSED / "全台總表.json"
pytestmark = pytest.mark.skipif(not INDEX.exists(), reason="還沒有跑 build.py")
BANNED = ("違法", "犯法", "洗錢", "哄抬", "炒作", "詐", "建議買", "建議賣", "可以買", "值得買", "看漲", "看跌", "會漲", "會跌", "將上漲", "將下跌", "增值潛力")
ASK, LOOK, REST = "房屋開價評估", "行情走勢", "更多"
MORE = ("值得查證的成交", "準確度檢驗", "資料來源與處理方式")
GO, EXAMPLE, CLEAR = "進行評估", "帶入範例", "清除內容"
CASUAL = ("你", "我們", "貴不貴", "房子", "估不準", "沒辦法", "價錢", "賣掉", "幾間", "一坪", "太少", "怪價", "？", "！",  # 規範：不用口語、反問、驚嘆
          "合理範圍", "正常範圍", "工具誤差", "命中率")  # 同一個概念只用一個名詞，這些是舊說法
CITY_ROWS = {r["縣市"]: r for r in json.loads(INDEX.read_text(encoding="utf-8"))["縣市"]} if INDEX.exists() else {}
HOUSE = {"ask_ping": 30.0, "ask_age": 20.0, "ask_total": 5, "ask_price": 1000.0}


def start(tab=ASK, **state):
    """把網頁跑起來，可以先指定分頁和記住的選項。"""
    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    page.session_state["tab"] = tab
    for key, value in state.items():
        page.session_state[key] = value
    return page.run()


def lines(page) -> list[str]:
    """照畫面順序列出所有文字，含指標、欄位名稱和表格。"""
    out = []
    for x in page.main:
        if x.type in ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "alert"):
            out.append(str(x.value))
        elif x.type == "metric":
            out.append(f"{x.label} {x.value}")
        elif x.type in ("selectbox", "radio", "number_input", "button"):
            out.append(str(x.label))
        elif x.type == "dataframe":
            out.append(x.value.to_csv())
    return out


def words(page) -> str:
    """把網頁上所有文字接在一起。"""
    return "\n".join(lines(page))


def check_words(page, where):
    """畫面不能壞、不能有門牌、不能有不該說的話和口語；名詞第一次出現時要有白話說明。"""
    assert not page.exception, where
    text = words(page)
    assert not [w for w in BANNED if w in text], where
    assert not [w for w in CASUAL if w in text], (where, [w for w in CASUAL if w in text])
    assert not re.search(r"\d+\s*(號|巷|弄)", text), where
    flat = text.replace("*", "")
    for name, meaning in wording.TERMS.items():
        at = flat.find(name)
        assert at < 0 or flat[at + len(name):].startswith(f"（{meaning}"), f"{where}：{name} 第一次出現時沒有說明"


def drawn(page) -> list[dict]:
    """讀出畫面上每張圖實際收到的資料表。"""
    out = []
    for x in page.main:
        if x.type == "vega_lite_chart":
            out.append([pa.ipc.open_stream(d.data.data).read_pandas() for d in x.proto.datasets])
    return out


def tables(page) -> list[pd.DataFrame]:
    """讀出畫面上的數字表。"""
    return [d.value for d in page.dataframe]


def number(text: str) -> float:
    """把「1,601」變成數字。"""
    return float(text.replace(",", ""))


def press(page, label):
    """按下寫著某幾個字的按鈕。"""
    return next(b for b in page.button if b.label == label).click().run()


def choose(page, city, zone, kind):
    """照順序選縣市、行政區、類型。"""
    page.selectbox(key="ask_city").select(city).run()
    if page.selectbox(key="ask_zone").value != zone:
        page.selectbox(key="ask_zone").select(zone).run()
    return page.radio(key="ask_kind").set_value(kind).run()


def fill_rest(page, kind, **change):
    """把剩下的欄位填完，按「進行評估」。"""
    house = HOUSE | {"ask_land" if kind == "透天" else "ask_floor": 20.0 if kind == "透天" else 3} | change
    for key, value in house.items():
        page.number_input(key=key).set_value(value)
    return press(page.run(), GO)


def biggest_zone(city, kind) -> str:
    """找這個縣市這種類型成交最多的行政區。"""
    t = pd.read_parquet(e.PROCESSED / city / "走勢.parquet")
    t = t[(t["類型"] == kind) & (t["行政區"] != e.WHOLE)] if (t["類型"] == kind).any() else t[t["行政區"] != e.WHOLE]
    return t.groupby("行政區")["筆數"].sum().idxmax()


def zones(city) -> list[str]:
    """列出走勢表裡有的行政區。"""
    t = pd.read_parquet(e.PROCESSED / city / "走勢.parquet")
    return [z for z in t["行政區"].unique() if z != e.WHOLE]


def check_answer_charts(page, ping, park=0.0):
    """評估結果頁：圖上的數字、旁邊的數字表和文字必須相同，最多兩張圖。"""
    figures, shown = drawn(page), tables(page)
    assert 1 <= len(figures) <= 2
    table = shown[0].set_index("項目")["單價"]
    low, high, middle, price = (table[k] for k in ("參考價格區間下限", "參考價格區間上限", "估計中間值", "您的開價"))
    everything = pd.concat([t for t in figures[0]])
    assert {low, high, middle, price} <= set(everything["值"].dropna().round(1))  # 圖＝表
    deals = everything[everything.get("項目") == charts.NEAR_NAME]["值"].tolist()
    assert sorted(deals) == sorted(table[[charts.NEAR_NAME]].tolist()) and len(deals) == 5
    text = words(page)
    assert f"每坪 {price:.1f} 萬元" in text  # 圖＝文字
    total_low, total_high = map(number, re.search(r"（([\d,]+) 萬至 ([\d,]+) 萬元）", page.subheader[0].value).groups())
    total_middle = number(re.search(r"約為 \*\*([\d,]+) 萬元", text)[1])
    for unit, total in ((low, total_low), (high, total_high), (middle, total_middle)):
        assert abs(unit * ping + park - total) <= 0.05 * ping + 0.5, (unit, total)  # 只差在四捨五入
    if len(figures) == 2:
        points = pd.concat(figures[1]).drop(columns=["字"]).drop_duplicates().reset_index(drop=True)
        assert set(points.columns) == {"類別", *charts.POINT_FIELDS}  # 不帶樓層、總價、完整日期和編號
        full = shown[1]
        assert len(points) == len(full.drop_duplicates()) and points["單價"].sum().round(1) == full.drop_duplicates()["單價"].sum().round(1)
        others = full[full["類別"] != "您的開價"]
        assert full[full["類別"] == "您的開價"]["單價"].tolist() == [price]
        cheaper = int((others["單價"] < price).sum())
        want = "均低於您的開價" if cheaper == len(others) else "均未低於您的開價" if not cheaper else f"{len(others)} 筆相似成交中，{cheaper} 筆的單價低於您的開價"
        assert want in text
    else:
        assert "暫不繪製相似成交散布圖" in text


def test_first_screen_is_the_form():
    """一打開就是房屋開價評估的空白表單，三個分頁照順序。"""
    page = start()
    assert page.title[0].value == "台灣房價助手" and [t.label for t in page.tabs] == [ASK, LOOK, REST]
    assert page.header[0].value == ASK
    assert {s.key for s in page.selectbox} == {"ask_city", "ask_zone", "ask_road"} and page.radio[0].key == "ask_kind"
    assert {n.key for n in page.number_input} == {f"ask_{k}" for k in ("ping", "age", "floor", "total", "price", "park")}
    assert all(w.value is None for w in [*page.selectbox, *page.radio, *page.number_input])
    check_words(page, "開啟")


def test_asks_for_missing_fields_politely():
    """沒填就按，要用「請」說明還要填哪些；樓層填反也要說明。"""
    page = press(start(), GO)
    assert page.warning[0].value.startswith("請填寫以下欄位：") and "縣市" in page.warning[0].value and "開價" in page.warning[0].value
    page = fill_rest(choose(start(), "新北市", "板橋區", "大樓"), "大樓", ask_floor=9)
    assert "請確認後重新填寫" in page.warning[0].value and not page.subheader


@pytest.mark.parametrize("price,want", [(20000.0, "開價高於參考價格區間"), (200.0, "開價低於參考價格區間"), (None, "開價位於參考價格區間內")])
def test_conclusion_first(price, want):
    """第一行是結論和區間，差距要等於畫面上的數字相減；必要的限制都要在。"""
    page = fill_rest(choose(start(), "新北市", "板橋區", "大樓"), "大樓", ask_total=14, ask_price=price or 1000.0)
    low, high = map(number, re.search(r"（([\d,]+) 萬至 ([\d,]+) 萬元）", page.subheader[0].value).groups())
    if price is None:
        page.number_input(key="ask_price").set_value(float(round((low + high) / 2))).run()
    line = page.subheader[0].value
    assert line.startswith(want)
    if price:
        gap = number(re.search(r"約 ([\d,]+) 萬元。", line)[1])
        assert gap == (price - high if price > high else low - price)
    text = words(page)
    for must in ("開價通常高於最後成交價", "屋況", "不是估價報告", "不預測價格漲跌", "不是鑑價結果", "並非保證", "最相似的 5 筆成交", "諮詢不動產估價師"):
        assert must in text, must
    check_words(page, want)
    check_answer_charts(page, 30)


def test_parking_is_added_back():
    """車位多填 200 萬、開價也多 200 萬，總價區間要剛好多 200 萬，單價和圖不變。"""
    page = fill_rest(choose(start(), "新北市", "板橋區", "大樓"), "大樓")
    read = lambda: [number(x) for x in re.search(r"（([\d,]+) 萬至 ([\d,]+) 萬元）", page.subheader[0].value).groups()]  # noqa: E731
    before, units = read(), tables(page)[0]["單價"].tolist()
    page.number_input(key="ask_park").set_value(200.0)
    page.number_input(key="ask_price").set_value(1200.0).run()
    assert [b - a for a, b in zip(before, read())] == [200, 200] and "以上總價均含車位價格 200 萬元" in words(page)
    assert tables(page)[0]["單價"].tolist() == units
    check_answer_charts(page, 30, 200)


def test_example_is_made_up():
    """範例按一下就有結果，並註明是虛構；資料裡不能有條件相同的成交。清除後要回到空白表單。"""
    page = press(start(), EXAMPLE)
    assert page.subheader and "虛構房屋" in page.info[0].value and "開價高於參考價格區間" in page.info[0].value
    check_words(page, "範例")
    check_answer_charts(page, 30)
    house = {k: page.session_state[f"ask_{k}"] for k in ("city", "zone", "kind", "ping", "age", "floor", "total", "price")}
    deals = pd.read_parquet(e.PROCESSED / house["city"] / "scored.parquet")
    same = deals[(deals["行政區"] == house["zone"]) & (deals["類型"] == house["kind"]) & (deals["樓層"] == house["floor"])
                 & (deals["總樓層"] == house["total"]) & ((deals["坪數"] - house["ping"]).abs() < 0.5) & ((deals["屋齡"] - house["age"]).abs() < 1)]
    assert same.empty
    page.number_input(key="ask_price").set_value(house["price"] + 10).run()
    assert "虛構房屋" not in words(page)
    page = press(page, CLEAR)
    assert not page.subheader and all(w.value is None for w in [*page.selectbox, *page.radio, *page.number_input])


def test_house_type_survives_fast_typing():
    """連續快速輸入時，網頁偶爾會漏掉已選的房屋類型；要自動還原。按「清除內容」則要真的清掉。"""
    page = choose(start(), "苗栗縣", "頭份市", "透天")
    page.session_state["ask_kind"] = None  # 模擬漏掉的情況
    page.run()
    assert page.radio(key="ask_kind").value == "透天" and any(n.key == "ask_land" for n in page.number_input)
    page = press(page, CLEAR)
    assert page.radio(key="ask_kind").value is None and all(w.value is None for w in page.selectbox)


def test_browsing_does_not_change_the_house():
    """填好房屋後去看其他縣市行情，回來時填寫的內容要還在。"""
    page = press(start(), EXAMPLE)
    answer = page.subheader[0].value
    page.session_state["tab"] = LOOK
    page.run()
    assert page.selectbox(key="trend_city").value == "新北市" and page.selectbox(key="trend_zone").value == "板橋區"
    page.selectbox(key="trend_city").select("高雄市").run()
    page.session_state["tab"] = ASK
    page.run()
    assert page.selectbox(key="ask_city").value == "新北市" and page.subheader[0].value == answer


@pytest.mark.parametrize("city", list(e.CITIES))
def test_every_city_answers_or_explains(city):
    """每個縣市、每種類型：未提供評估的要說明原因並改給行情；可評估的，結論、誤差、涵蓋比例和圖都要和檢驗結果一致。"""
    tested = json.loads((e.PROCESSED / city / "測試結果.json").read_text(encoding="utf-8"))
    road = json.loads((e.PROCESSED / "路名比較.json").read_text(encoding="utf-8"))["結果"]
    for kind in e.TYPES:
        page = choose(start(), city, biggest_zone(city, kind), kind)
        where, opened = f"{city} {kind}", CITY_ROWS[city]["類型"][kind]["開放"]
        check_words(page, where)
        assert any(n.key == "ask_price" for n in page.number_input) is opened, where
        if not opened:
            why = "成交樣本不足" if CITY_ROWS[city]["類型"][kind]["程度"] == "資料太少" else "未通過準確度檢驗"
            assert f"本區此類房屋{'的' if why[0] == '成' else ''}{why}，暫不提供價格評估" in page.warning[0].value, where
            assert "當地成交行情" in words(page) or "無法計算行情" in words(page), where
            continue
        page = fill_rest(page, kind)
        check_words(page, where)
        check_answer_charts(page, 30)
        plain, best, tried = tested["類型"][kind]["指定版"]["模型誤差"], tested["類型"][kind]["採用版"]["模型誤差"], road[city][kind]
        text = words(page)  # 沒填路段，用的是不看路段的版本，誤差和涵蓋比例都要是那一版的
        assert f"為 {plain:.1%}" in text and f"實際有 {tried['未填路段涵蓋率']:.1%} 落在區間內" in text, where
        assert "涵蓋 90% 的同類成交" in text and ("本結果僅供參考" in text) is (plain > 0.10), where
        assert ("參考價格區間通常會縮小" in text) is tried["通常會變小"] and ("填寫路段後" in text) is (tried["通常會變小"] or best < plain), where


@pytest.mark.parametrize("city", list(e.CITIES))
def test_every_city_smallest_zone(city):
    """成交最少的行政區也不能壞：可以填寫開價，或說明暫不提供評估。"""
    page = start()
    page.selectbox(key="ask_city").select(city).run()
    shown = page.selectbox(key="ask_zone").options[-1]
    zone = next(z for z in zones(city) if len(zones(city)) == 1 or wording.plain(z) == shown)
    for kind in e.TYPES:
        page = choose(start(), city, zone, kind)
        check_words(page, f"{city} {zone} {kind}")
        assert any(n.key == "ask_price" for n in page.number_input) or "暫不提供價格評估" in words(page)


def test_failed_check_is_not_called_too_few():
    """檢驗未通過的四個地方，不能說成樣本不足。"""
    failed = {(c, k) for c, r in CITY_ROWS.items() for k, v in r["類型"].items() if not v["開放"] and v["程度"] != "資料太少"}
    assert failed == {("嘉義市", "大樓"), ("基隆市", "透天"), ("南投縣", "大樓"), ("金門縣", "大樓")}
    for city, kind in failed:
        page = choose(start(), city, biggest_zone(city, kind), kind)
        assert "未通過準確度檢驗，暫不提供價格評估" in page.warning[0].value and "樣本不足" not in page.warning[0].value, city


def test_middle_price_is_the_engine_estimate():
    """估計中間值要等於引擎算出的估價乘坪數，再加車位；而且落在區間裡。"""
    page = fill_rest(choose(start(), "新北市", "板橋區", "大樓"), "大樓", ask_park=200.0)
    middle = number(re.search(r"約為 \*\*([\d,]+) 萬元", words(page))[1])
    low, high = map(number, re.search(r"（([\d,]+) 萬至 ([\d,]+) 萬元）", page.subheader[0].value).groups())
    deals = pd.read_parquet(e.PROCESSED / "新北市" / "scored.parquet")
    read = lambda name: json.loads((e.PROCESSED / "新北市" / name).read_text(encoding="utf-8"))  # noqa: E731
    settings, bounds = read("settings.json")["指定版設定"], read("bounds.json")
    model = e.with_bounds(e.fit(deals, {t: e.Settings(**s) for t, s in settings.items()}, bounds["起算日"]), bounds["往後估_不看路段"])
    ans = e.quote(model, {"行政區": "板橋區", "類型": "大樓", "屋齡": 20, "坪數": 30, "樓層": 3, "總樓層": 5, "開價": 1000, "車位價": 200})
    assert middle == round(ans["估價"] * 30 + 200) and low < middle < high


def test_parking_note_is_visible():
    """坪數欄位下方直接看得到要先扣除車位；透天通常沒有這個問題，不顯示。"""
    assert "權狀所載坪數常包含車位，請先扣除車位坪數" in words(start())
    assert "常包含車位" not in words(choose(start(), "新北市", "板橋區", "透天"))


def test_road_name_uses_the_better_version():
    """填寫路段就用看路段的版本，誤差、涵蓋比例和圖都要換成那一版的。"""
    page = fill_rest(choose(start(), "新北市", "板橋區", "大樓"), "大樓")
    assert "填寫路段後，參考價格區間通常會縮小，估計結果也較準確" in words(page) and "7.9%" in words(page)
    before = page.subheader[0].value
    page.selectbox(key="ask_road").select_index(0).run()
    assert "填寫路段後" not in words(page) and "5.8%" in words(page) and "88.6%" in words(page) and page.subheader[0].value != before
    check_answer_charts(page, 30)


@pytest.mark.parametrize("city", list(e.CITIES))
def test_every_city_other_pages(city):
    """每個縣市的行情走勢三種類型、和「更多」的三頁都打開一次；走勢圖上的數字要等於指標和數字表。"""
    page = start(LOOK, keep_look_city=city)
    for kind in e.TYPES:
        page.selectbox(key="trend_kind").select(kind).run()
        assert page.selectbox(key="trend_city").value == city and page.selectbox(key="trend_kind").value == kind
        check_words(page, f"{city} {kind} 走勢")
        if not drawn(page):
            assert "無法繪製走勢" in words(page)
            continue
        price, count = drawn(page)  # 剛好兩張：單價、成交筆數，各用各的縱軸
        table = tables(page)[0].set_index("季別")
        line = pd.concat(price).dropna(subset=["中位數"]).drop_duplicates("季別").set_index("季別")["中位數"]
        assert line.sort_index().equals(table["中位數"].dropna().sort_index().astype(line.dtype)), f"{city} {kind}"
        assert pd.concat(count).set_index("季別")["成交筆數"].sort_index().tolist() == table["成交筆數"].sort_index().tolist()
        assert page.metric[0].value in {f"{v:.1f} 萬元／坪" for v in line} and page.metric[0].value.split()[0] in words(page)
    for name in MORE:
        page = start(REST, keep_look_city=city, more=name)
        assert page.header[0].value == name
        check_words(page, f"{city} {name}")
    for kind in e.TYPES:
        page = start(REST, keep_look_city=city, keep_look_kind=kind, more=MORE[0])
        check_words(page, f"{city} {kind} 清單")
        assert ("暫不提供查證清單" in words(page)) is not CITY_ROWS[city]["類型"][kind]["開放"], f"{city} {kind}"


@pytest.mark.parametrize("kind", e.TYPES)
def test_error_chart_equals_the_national_table(kind):
    """估計誤差圖：長條、數字表、標題都要和全台總表一致，由低到高，沒檢驗的縣市不畫但要寫出來。"""
    page = start(REST, more=MORE[1], error_kind=kind)
    check_words(page, kind)
    want = {wording.plain(c): round(r["類型"][kind]["工具誤差"] * 100, 1) for c, r in CITY_ROWS.items() if r["類型"][kind]["工具誤差"] is not None}
    bars = pd.concat([t for t in drawn(page)[0] if "縣市" in t.columns]).drop_duplicates("縣市")
    assert dict(zip(bars["縣市"], bars["估計誤差"])) == want == dict(zip(tables(page)[0]["縣市"], tables(page)[0]["估計誤差"]))
    assert bars["估計誤差"].is_monotonic_increasing
    good = sum(v <= 10 for v in want.values())
    assert f"{len(want)} 個完成檢驗的縣市中，{good} 個的估計誤差在 10% 以內" in words(page)
    for c in set(map(wording.plain, CITY_ROWS)) - set(want):
        assert c in words(page).split("未檢驗的縣市：")[1].split("。")[0]


def test_reasons_match_the_saved_list():
    """清單裡的「可能原因」和點開後即時產生的說明，必須是同一組原因。"""
    page = start(REST, more=MORE[0])
    city = "新北市"
    deals = pd.read_parquet(e.PROCESSED / city / "scored.parquet")
    read = lambda name: json.loads((e.PROCESSED / city / name).read_text(encoding="utf-8"))  # noqa: E731
    bounds = read("bounds.json")
    model = e.with_bounds(e.fit(deals, {t: e.Settings(**s) for t, s in read("settings.json")["設定"].items()}, bounds["起算日"]), bounds["清單"])
    ref = e.Reference.build(deals)
    for i in deals.index[deals["怪價"] != ""][::25]:
        found = e.reasons(deals.loc[i], e.similar(model, deals.loc[[i]]), ref) or [e.NO_REASON]
        assert "、".join(dict.fromkeys(name for name, _ in found)) == deals.at[i, "原因"]
    assert "可能原因" in words(page)


def test_loads_only_the_chosen_city(monkeypatch):
    """一打開什麼成交都不讀；選了新北，也不能去讀其他縣市。"""
    seen, real = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path, *a, **k: (seen.append(str(path)), real(path, *a, **k))[1])
    import streamlit as st
    st.cache_data.clear()
    page = start()
    assert not seen
    page.selectbox(key="ask_city").select("新北市").run()
    assert seen and all("新北市" in p and "scored" not in p for p in seen), seen
    fill_rest(choose(page, "新北市", "板橋區", "大樓"), "大樓")
    assert any("scored" in p for p in seen) and all("新北市" in p for p in seen), seen


def test_readme_uses_the_same_terms():
    """README 的名詞和畫面一致，也不用口語和舊說法。"""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not [w for w in CASUAL if w in text], [w for w in CASUAL if w in text]
    assert all(f"| {name} | {meaning} |" in text for name, meaning in wording.TERMS.items())


def test_license_is_shown():
    """「資料來源與處理方式」和 README 都要標示資料集、授權條款和下載日期；第三方授權要有全文。"""
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    page, readme = words(start(REST, more=MORE[2])), (ROOT / "README.md").read_text(encoding="utf-8")
    for text in (page, readme):
        for must in ("政府資料開放授權條款－第1版", "https://data.gov.tw/license", "https://data.gov.tw/dataset/25119",
                     "本期發布之不動產買賣實價登錄批次資料", "taiwan-atlas", index["下載日期"]):
            assert must in text, must
    mit = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "Copyright (c) 2020 Daniel Kao" in mit and "Permission is hereby granted" in mit and "WITHOUT WARRANTY OF ANY KIND" in mit


def test_no_banned_words_in_code():
    text = "".join((ROOT / f).read_text(encoding="utf-8") for f in ("app.py", "engine.py", "README.md"))
    assert not [w for w in BANNED if w in text]


def test_saved_files_have_no_house_number():
    """存檔不能有門牌號碼、備註原文、官方編號。"""
    for path in e.PROCESSED.glob("*/scored.parquet"):
        df = pd.read_parquet(path)
        assert not df["路段"].str.contains(r"[0-9０-９]|[一二三四五六七八九十百]+(?:號(?![路巷])|弄)", regex=True).any(), path
        assert not {"備註", "編號", "土地位置建物門牌", "特殊關係"} & set(df.columns), path


def test_saved_results_follow_the_rules():
    """每個縣市存下來的結論，都要和過關標準重新算的一樣；沒過關的類型不能留在估價資料裡。"""
    for city in e.CITIES:
        tested = json.loads((e.PROCESSED / city / "測試結果.json").read_text(encoding="utf-8"))
        assert {t: e.judge(tested["類型"][t]) for t in e.TYPES} == tested["結論"], city
        opened = {t for t in e.TYPES if tested["結論"][t]["開放"]}
        path = e.PROCESSED / city / "scored.parquet"
        assert path.exists() == bool(opened), city
        if opened:
            assert set(pd.read_parquet(path)["類型"]) == opened, city


def test_flag_rule():
    """清單裡的每一筆都要在合理範圍外，而且至少離估價 20%。"""
    for path in e.PROCESSED.glob("*/scored.parquet"):
        odd = pd.read_parquet(path).query("怪價 != ''")
        assert ((odd["單價"] < odd["下限"]) | (odd["單價"] > odd["上限"])).all(), path
        assert (odd["偏離"].abs() >= e.MIN_GAP - 1e-9).all() and (odd["原因說明"] != "").all(), path


def test_trend_files():
    """22 縣市的走勢都從 2016 年開始；筆數不夠的季沒有中位數；最後一季標還沒登記完。"""
    for city in e.CITIES:
        t = pd.read_parquet(e.PROCESSED / city / "走勢.parquet")
        assert t["季"].min() == pd.Timestamp("2016-01-01"), city
        assert t.loc[t["筆數"] < e.QUARTER_MIN, "中位數"].isna().all() and t.loc[t["筆數"] >= e.QUARTER_MIN, "中位數"].notna().all(), city
        assert t.loc[t["季"] == t["季"].max(), "未登記完"].all(), city


def test_functions_have_plain_chinese_notes():
    """每個函式都要有一句中文說明（測試檔以外）。"""
    for path in ROOT.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert re.search(r"[一-鿿]", ast.get_docstring(node) or ""), f"{path.name} 的 {node.name} 沒有說明"
