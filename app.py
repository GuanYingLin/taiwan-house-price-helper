"""台灣房價助手｜Streamlit 介面。

執行：streamlit run app.py
第一頁是房屋開價評估，第二頁是行情走勢，其他收在「更多」。用詞取自 wording.py，圖表取自 charts.py。
"""
import importlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import engine
import wording

for module in (engine, wording, charts):  # Streamlit 更新程式時只重跑 app.py，重新載入才會用到最新的模組
    importlib.reload(module)
from wording import CLEANING, FAKES, GRADES, KINDS, ORDERS, TERMS, change, plain, quarter, reason_names, term, year_month  # noqa: E402

ROOT = Path(__file__).resolve().parent
NOISY = 0.04  # 某區列入清單的比例超過這個，就提醒誤列的可能較高
FIRST_CITY = "新北市"  # 看行情時，還沒選縣市就先顯示這裡
ONE_ZONE = ("新竹市", "嘉義市")  # 官方檔沒有寫這兩個市的行政區
MINE = "您的開價"
EXAMPLE = {"city": "新北市", "zone": "板橋區", "kind": "大樓", "road": None, "ping": 30.0, "age": 15.0, "floor": 8,
           "total": 15, "land": None, "price": 2980.0, "park": None}  # 虛構的房屋，不是實際案件
NAMES = {"city": "縣市", "zone": "行政區", "kind": "房屋類型", "ping": "坪數", "age": "屋齡", "floor": "所在樓層",
         "total": "總樓層數", "land": "土地面積", "price": "開價"}

st.set_page_config(page_title="台灣房價助手", layout="wide")
C = charts.LIGHT if st.context.theme.type == "light" else charts.DARK
st.html(f"<style>{(ROOT / 'theme.css').read_text(encoding='utf-8')}</style>")


# ---------------------------------------------------------------------------
# 讀資料：一打開只讀總表，選到哪個縣市才讀那個縣市
# ---------------------------------------------------------------------------
def stamp(folder: Path) -> float:
    """看某個資料夾最後更新的時間，資料有更新時網頁才會重讀。"""
    return max((p.stat().st_mtime for p in folder.glob("*.*")), default=0.0)


def read_json(path: Path):
    """讀一個 JSON 檔。"""
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_index(version: float) -> dict:
    """讀全台總表：每個縣市有沒有過關、誤差多少。"""
    return read_json(engine.PROCESSED / "全台總表.json")


@st.cache_data(max_entries=6)
def load_trend(city: str, version: float) -> pd.DataFrame:
    """讀一個縣市的每季走勢（檔案很小，切換很快）。"""
    return pd.read_parquet(engine.PROCESSED / city / "走勢.parquet")


@st.cache_data(max_entries=3, show_spinner="正在讀取成交資料")
def load_deals(city: str, version: float) -> pd.DataFrame:
    """讀一個縣市已評分的成交；需要評估價格時才讀。"""
    df = pd.read_parquet(engine.PROCESSED / city / "scored.parquet")
    df["路段"] = df["路段"].str.replace("[\ue000-\uf8ff]", "□", regex=True)  # 官方自造字，一般電腦顯示不出來
    return df


@st.cache_data(max_entries=6)
def load_reports(city: str, version: float) -> dict:
    """讀一個縣市的測試結果、驗證結果和清洗紀錄。"""
    folder = engine.PROCESSED / city
    check = folder / "驗證結果.json"
    return {"測試": read_json(folder / "測試結果.json"), "驗證": read_json(check) if check.exists() else None,
            "清洗": pd.read_csv(folder / "清洗紀錄.csv")}


@st.cache_data(max_entries=6)
def load_towns(city: str) -> dict:
    """讀一個縣市的行政區界線。"""
    return read_json(ROOT / "data/ref/行政區" / f"{city}.json")


MODELS = {"清單": ("設定", "清單"), "看房子": ("設定", "往後估"), "看房子_沒選路段": ("指定版設定", "往後估_不看路段")}


@st.cache_resource(max_entries=6, show_spinner="正在比對相似成交")
def load_model(city: str, kind: str, use: str, version: float) -> engine.Model:
    """只用選到的縣市、選到的類型重建模型，並套上測試時定好的範圍界線（各類型本來就分開算，結果一樣）。"""
    folder = engine.PROCESSED / city
    settings, ruler = MODELS[use]
    trades = load_deals(city, version)
    bounds = read_json(folder / "bounds.json")
    model = engine.fit(trades[trades["類型"] == kind], {
        t: engine.Settings(**s) for t, s in read_json(folder / "settings.json")[settings].items()}, bounds["起算日"])
    return engine.with_bounds(model, bounds[ruler])


if not (engine.PROCESSED / "全台總表.json").exists():
    st.error("尚未找到整理完成的資料。請依 README 的步驟執行 download.py 與 build.py。")
    st.stop()

INDEX = load_index((engine.PROCESSED / "全台總表.json").stat().st_mtime)
ROAD_FILE = engine.PROCESSED / "路名比較.json"
CITY_ROWS = {r["縣市"]: r for r in INDEX["縣市"]}
DATA_END = pd.Timestamp(INDEX["資料到"])
SOURCE = f"資料來源：內政部不動產實價登錄，登記至 {DATA_END:%Y-%m-%d}。"


def without_road(city: str, kind: str) -> dict:
    """讀未填路段時的檢驗結果：區間實際涵蓋多少成交、填寫後區間是否通常會縮小。"""
    tried = read_json(ROAD_FILE)["結果"] if ROAD_FILE.exists() else {}
    return tried.get(city, {}).get(kind, {})


def trend_of(city: str) -> pd.DataFrame:
    """拿某縣市的走勢表。"""
    return load_trend(city, stamp(engine.PROCESSED / city))


# ---------------------------------------------------------------------------
# 欄位：記住填過的東西，換頁再回來不用重填
# 第一頁填的房子自己記一份；看行情、看清單的頁共用另一份，一開始跟著第一頁走，之後怎麼換都不會動到填好的房子
# ---------------------------------------------------------------------------
def group(page: str) -> str:
    """第一頁記在 ask，其他頁共用 look。"""
    return "ask" if page == "ask" else "look"


def keep(page: str, name: str, value) -> None:
    """記住一個欄位的值；第一頁換了地點或類型，其他頁也跟著換。"""
    mine = f"keep_{group(page)}_{name}"
    if page == "ask" and value is not None and st.session_state.get(mine) != value:
        st.session_state[f"keep_look_{name}"] = value
    st.session_state[mine] = value


def remember(page: str, name: str, options: list | None = None, default=None) -> str:
    """準備一個欄位的初始值：優先用記住的；選項裡沒有就回到預設。回傳欄位代號。"""
    key = f"{page}_{name}"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"keep_{group(page)}_{name}", default)
    if options is not None and st.session_state[key] not in options:
        st.session_state[key] = default if default in options else None
    return key


def choose(box, page: str, name: str, label: str, options: list, default=None, **more):
    """放一個選單，並記住選了什麼；沒有預設值的，一開始是空的。"""
    value = box.selectbox(label, options, index=None if default is None else 0, key=remember(page, name, options, default), **more)
    keep(page, name, value)
    return value


def fill(box, name: str, label: str, low, high, step, hint: str, **more):
    """放一個填數字的格子，還沒填時是空的，並記住填了什麼。"""
    value = box.number_input(label, low, high, value=None, step=step, key=remember("ask", name), placeholder=hint, **more)
    keep("ask", name, value)
    return value


def zones_of(city: str) -> list[str]:
    """列出一個縣市的行政區，成交多的排前面。"""
    sizes = trend_of(city).groupby(["行政區", "類型"])["筆數"].sum().drop(engine.WHOLE)
    return sizes.groupby(level=0).sum().sort_values(ascending=False).index.tolist()


def zone_name(zone: str) -> str:
    """行政區在選單上的寫法；官方資料沒有分區的市要註明。"""
    return "不分區（官方未載明）" if zone in ONE_ZONE else plain(zone)


def pick_place(page: str) -> tuple[str, str, str]:
    """行情與清單用的三個選單：縣市、行政區（可以選全部）、類型。"""
    a, b, c = st.columns(3)
    city = choose(a, page, "city", "縣市", list(engine.CITIES), FIRST_CITY, format_func=plain) or FIRST_CITY
    zones = zones_of(city) if city in ONE_ZONE else [engine.WHOLE, *zones_of(city)]
    zone = choose(b, page, "zone", "行政區", zones, zones[0], format_func=zone_name) or zones[0]
    most = trend_of(city).query("行政區 == @engine.WHOLE").groupby("類型")["筆數"].sum().idxmax()
    kind = choose(c, page, "kind", "房屋類型", list(engine.TYPES), most, format_func=KINDS.get) or most
    return city, zone, kind


# ---------------------------------------------------------------------------
# 共用的版面：圖、數字表、名詞說明
# ---------------------------------------------------------------------------
def figure(title: str, chart, note: str, table: pd.DataFrame, unit: str, name: str) -> None:
    """一張圖的固定寫法：標題寫結論、圖、一句解讀、單位與來源，並可展開看圖上的數字。"""
    st.markdown(f"**{title}**")
    st.altair_chart(chart, width="stretch")
    st.caption(f"{note}單位：{unit}。{SOURCE}")
    with st.expander(f"查看{name}的數字"):
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "單價": st.column_config.NumberColumn(charts.UNIT, format="%.1f"),
            "中位數": st.column_config.NumberColumn("單價中位數（萬元／坪）", format="%.1f"),
            "成交筆數": st.column_config.NumberColumn(format="localized"),
            "估計誤差": st.column_config.NumberColumn("估計誤差（%）", format="%.1f"),
            "屋齡": st.column_config.NumberColumn("屋齡（年）")})


def glossary(*names: str) -> None:
    """頁尾的名詞說明，讓使用者可以再看一次。"""
    with st.expander("名詞說明"):
        st.markdown("\n".join(f"- {term(name)}" for name in names))


def floor_text(row) -> str:
    """把樓層寫成「5／14 樓」；透天只寫總樓層。"""
    return f"{row['樓層']}／{row['總樓層']} 樓" if row["樓層"] else f"總樓層 {row['總樓層']} 層"


def comps_cards(near: pd.DataFrame) -> None:
    """把最相似的 5 筆成交寫成卡片；電腦上並排，手機上下排列。"""
    for box, (_, r) in zip(st.columns(len(near)), near.iterrows()):
        park = f"  \n另有車位 {r['車位價']:,.0f} 萬元" if r["有車位"] else ""
        with box.container(border=True):
            st.markdown(f"**{r['房價']:,.0f} 萬元**  \n單價每坪 {r['單價']:.1f} 萬元  \n"
                        f"{r['路段']}，{year_month(r['交易日'])} 成交  \n"
                        f"{r['坪數']:.0f} 坪，屋齡 {r['屋齡']:.0f} 年  \n{floor_text(r)}{park}")


def comps_table(near: pd.DataFrame) -> None:
    """列出最相似的 5 筆成交的完整數字；只寫路段，不寫門牌號碼。"""
    show = near.assign(成交年月=near["交易日"].map(year_month), 樓層=[floor_text(r) for _, r in near.iterrows()])
    st.dataframe(show[["路段", "成交年月", "屋齡", "坪數", "樓層", "房價", "單價", "換算單價", "提示"]], hide_index=True,
                 width="stretch", column_config={
        "屋齡": st.column_config.NumberColumn("屋齡（年）", format="%.0f"),
        "坪數": st.column_config.NumberColumn("坪數（不含車位）", format="%.1f"),
        "房價": st.column_config.NumberColumn("房價（萬元，不含車位）", format="%.0f"),
        "單價": st.column_config.NumberColumn(charts.UNIT, format="%.1f"),
        "換算單價": st.column_config.NumberColumn("依本屋條件換算的單價（萬元／坪）", format="%.1f",
                                              help="將屋齡、坪數、樓層與成交時間調整為與本屋相同後的單價"),
        "提示": st.column_config.TextColumn("官方備註")})


def breakdown_table(table: pd.DataFrame) -> None:
    """列出估計中間值由行政區基準逐項調整的過程。"""
    show = table.assign(影響=[f"{v:+.0%}" if pd.notna(v) else "基準" for v in table["影響"]])
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "影響": st.column_config.TextColumn("調整幅度"),
        "調整後單價": st.column_config.NumberColumn("調整後單價（萬元／坪）", format="%.1f")})


def zone_note(tested: dict, zone: str, kind: str) -> str:
    """查檢驗結果：這個行政區的這種類型有沒有需要留意的地方。"""
    for r in tested["行政區"]:
        if r["行政區"] == zone and r["類型"] == kind:
            if r["模型誤差"] >= r["中位數誤差"]:
                return f"{plain(zone)}{kind}的檢驗結果未優於當地行情，請審慎參考。"
            if r["合理範圍命中率"] < engine.HIT_FLOOR:
                return f"{plain(zone)}{kind}的參考價格區間偏窄，檢驗時僅 {r['合理範圍命中率']:.1%} 的成交落在區間內。"
    return ""


# ---------------------------------------------------------------------------
# 暫不提供評估時：說明原因，改為提供行情
# ---------------------------------------------------------------------------
def closed_title(city: str, kind: str) -> str:
    """分清楚是成交樣本不足，還是未通過準確度檢驗。"""
    r = CITY_ROWS[city]["類型"][kind]
    return "本區此類房屋的成交樣本不足" if r["開放"] or r["程度"] == "資料太少" else "本區此類房屋未通過準確度檢驗"


def closed_reason(city: str, kind: str) -> str:
    """說明為什麼暫不提供評估，附上檢驗數字。"""
    r, place = CITY_ROWS[city]["類型"][kind], f"{plain(city)}{kind}"
    if r["程度"] == "資料太少":
        return f"{place}於 2026 年可供檢驗的成交為 {r['測試筆數']} 筆，未達 {engine.MIN_TEST} 筆，無法確認準確度。"
    if r["程度"] == "範圍罩不住":
        return f"以 2026 年的實際成交檢驗，{place}僅有 {r['合理範圍命中率']:.1%} 落在推估的價格區間內，未達 {engine.HIT_FLOOR:.0%} 的標準。"
    return f"以 2026 年的實際成交檢驗，{place}的估計結果未優於當地成交行情。"


def market(city: str, zone: str, kind: str) -> None:
    """改為提供最近的成交行情；這一區筆數不足就看整個縣市。"""
    table = trend_of(city)
    for area in dict.fromkeys([zone, engine.WHOLE]):
        rows = table[(table["行政區"] == area) & (table["類型"] == kind)].reset_index(drop=True)
        drawn = rows[rows["中位數"].notna() & ~rows["未登記完"]]
        if drawn.empty:
            continue
        last, place = drawn.iloc[-1], plain(city if area in (engine.WHOLE, city) else f"{city}{area}")
        st.markdown(f"**當地成交行情**：{quarter(last['季'])}，{place}{kind}成交 {last['筆數']:,} 筆。"
                    f"{term('單價')}的{term('中位數')}為每坪 **{last['中位數']:.1f} 萬元**。")
        data = charts.trend_data(rows)
        gap = f"折線中斷處，代表該季成交未達 {engine.QUARTER_MIN} 筆。" if drawn.index[-1] - drawn.index[0] + 1 > len(drawn) else ""
        figure(f"{quarter(last['季'])}，{place}{kind}的單價中位數為每坪 {last['中位數']:.1f} 萬元", charts.trend_charts(data, C)[0],
               f"各季成交房屋的屋齡與面積不同，不宜直接用以判斷個別房屋的價格。{gap}",
               data[["季別", "中位數", "成交筆數", "備註"]].iloc[::-1], "萬元／坪", "行情走勢圖")
        return
    st.markdown(f"{plain(city)}{kind}的成交筆數不足，無法計算行情。")


def not_offered(city: str, zone: str, kind: str, reason: str) -> None:
    """先說結論，再說原因，最後說可以怎麼做。"""
    st.warning(f"**{closed_title(city, kind)}，暫不提供價格評估。**  \n{reason}您可以先參考當地成交行情。")
    others = [t for t in engine.TYPES if CITY_ROWS[city]["類型"][t]["開放"] and t != kind]
    if others:
        st.caption(f"{plain(city)}目前可提供評估的類型：{'、'.join(others)}。")
    market(city, zone, kind)


# ---------------------------------------------------------------------------
# 第一頁：房屋開價評估
# ---------------------------------------------------------------------------
def use_example() -> None:
    """把虛構的範例房屋填進表單，直接顯示結果。"""
    for name, value in EXAMPLE.items():
        st.session_state[f"ask_{name}"] = value
        keep("ask", name, value)
    st.session_state["asked"] = True


def start_over() -> None:
    """把表單清空。"""
    for name in EXAMPLE:
        st.session_state[f"ask_{name}"] = None
        keep("ask", name, None)
    st.session_state["asked"] = False


def is_example() -> bool:
    """看表單裡填的是不是範例房屋，一格都沒改過。"""
    return all(st.session_state.get(f"keep_ask_{k}") == v for k, v in EXAMPLE.items())


def ask_now() -> None:
    """按下按鈕後才顯示結果；之後修改欄位，結果會跟著更新。"""
    st.session_state["asked"] = True


def page_check() -> None:
    """填寫一間房屋，說明開價在參考價格區間的哪裡。電腦上左邊填寫、右邊看結果；手機上下排列。"""
    st.header("房屋開價評估", anchor=False)
    st.write(f"請填寫房屋條件與開價。本工具會比對相似的實際成交，提供{term('參考價格區間')}。")
    with st.container(horizontal=True):
        st.button("帶入範例", on_click=use_example)
        st.button("清除內容", on_click=start_over)
    hint = st.empty()  # 帶入範例時，先在這裡寫出結果，手機上不用往下找
    left, right = st.columns(2, gap="large")
    with left:
        house, blocked = house_form()
    said, ans, model = "", None, None
    with right:
        if blocked:
            not_offered(house["city"], house["zone"], house["kind"], blocked)
        elif not st.session_state.get("asked"):
            st.caption("完成填寫後，請按「進行評估」，結果會顯示於此。")
        elif empty := [NAMES[k] for k, v in house.items() if v is None and k in NAMES]:
            st.warning(f"請填寫以下欄位：{'、'.join(empty)}。")
        elif house["floor"] > house["total"]:
            st.warning("所在樓層高於總樓層數，請確認後重新填寫。")
        else:
            said, ans, model = answer(house)
    if said and is_example():
        hint.info(f"已帶入範例。此為虛構房屋，並非實際案件。評估結果：**{said}**。")
    if ans:
        answer_more(ans, house, model)
    glossary(*TERMS)


def house_form() -> tuple[dict, str]:
    """所有要填寫的欄位；回傳（填寫內容, 暫不提供評估的原因）。不提供評估時就不用再往下填。"""
    a, b = st.columns(2)
    city = choose(a, "ask", "city", "縣市", list(engine.CITIES), format_func=plain, placeholder="請選擇縣市")
    zones = zones_of(city) if city else []
    zone = choose(b, "ask", "zone", "行政區", zones, zones[0] if city in ONE_ZONE else None, format_func=zone_name,
                  placeholder="請選擇行政區" if city else "請先選擇縣市", disabled=not city)
    key = remember("ask", "kind", list(engine.TYPES))
    if st.session_state[key] is None:  # 圓鈕選了就無法取消；變成空的是連續快速輸入時漏掉了，還原成剛才選的
        st.session_state[key] = st.session_state.get("keep_ask_kind")
    kind = st.radio("房屋類型", engine.TYPES, index=None, key=key, format_func=KINDS.get, horizontal=True)
    keep("ask", "kind", kind or st.session_state.get("keep_ask_kind"))
    place, roads = {"city": city, "zone": zone, "kind": kind}, []
    if city and zone and kind:
        if not CITY_ROWS[city]["類型"][kind]["開放"]:
            return place, closed_reason(city, kind)
        trades = load_deals(city, stamp(engine.PROCESSED / city))
        pool = trades[(trades["行政區"] == zone) & (trades["類型"] == kind)]
        if len(pool) < engine.MIN_ZONE:
            return place, f"{plain(zone)}{kind}近 3 年可供比較的成交為 {len(pool)} 筆，未達 {engine.MIN_ZONE} 筆。"
        roads = sorted(pool["路段"].unique())
    road = choose(st, "ask", "road", "路段（選填）", roads, disabled=not roads, help="多數地區填寫後，估計結果較準確。",
                  placeholder="可輸入路段名稱搜尋" if roads else "請先選擇行政區與房屋類型")
    with st.container(horizontal=True):
        ping = fill(st, "ping", "坪數（不含車位）", 5.0, 300.0, 1.0, "例如 30", format="%.1f",
                    help="請填寫權狀所載的建物坪數。車位若有獨立權狀，則未計入建物坪數，無須扣除。")
        age = fill(st, "age", "屋齡（年）", 0.0, 80.0, 1.0, "例如 15", format="%.0f")
    if kind != "透天":
        st.caption("權狀所載坪數常包含車位，請先扣除車位坪數。")  # 依內政部實價查詢網的單價算法：總面積先減車位面積
    with st.container(horizontal=True):
        if kind == "透天":
            land, floor = fill(st, "land", "土地面積（坪）", 1.0, 1000.0, 1.0, "例如 20", format="%.1f"), 0
        else:
            land, floor = 0.0, fill(st, "floor", "所在樓層", 1, 60, 1, "例如 3")
        total = fill(st, "total", "總樓層數", 1, 60, 1, {"公寓": "例如 5", "透天": "例如 3"}.get(kind, "例如 14"))
    with st.container(horizontal=True):
        price = fill(st, "price", "開價（萬元，含車位）", 10.0, 100000.0, 10.0, "例如 1500", format="%.0f")
        park = fill(st, "park", "車位價格（萬元，選填）", 0.0, 5000.0, 10.0, "無車位", format="%.0f")
    st.button("進行評估", type="primary", on_click=ask_now, width="stretch")
    return place | {"road": road, "ping": ping, "age": age, "floor": floor, "total": total, "land": land,
                    "price": price, "park": park or 0.0}, ""


def tested_error(tested: dict, kind: str, road: str | None) -> float:
    """這種類型的估計誤差；未填路段時採用不看路段的版本，誤差也要用那一版的。"""
    return tested["類型"][kind]["採用版" if road else "指定版"]["模型誤差"]


def verdict(price: float, low: float, high: float, unit: float, ans: dict) -> tuple[str, str]:
    """開價在區間的哪裡：回傳（結論, 差多少）。差距用畫面上的整數相減，數字才會對得起來。"""
    if unit > ans["上限"]:
        gap = round(price) - round(high)
        return "開價高於參考價格區間", f"，高出上限{f'約 {gap:,} 萬元' if gap >= 1 else '不到 1 萬元'}"
    if unit < ans["下限"]:
        gap = round(low) - round(price)
        return "開價低於參考價格區間", f"，低於下限{f'約 {gap:,} 萬元' if gap >= 1 else '不到 1 萬元'}"
    return "開價位於參考價格區間內", ""


def answer(house: dict) -> tuple[str, dict | None, engine.Model | None]:
    """先寫結論，再寫依據與檢驗結果；回傳（結論, 估計內容, 模型），圖表和成交紀錄由下方整列顯示。"""
    city, zone, kind, road = (house[k] for k in ("city", "zone", "kind", "road"))
    version, place = stamp(engine.PROCESSED / city), f"{plain(city)}{kind}"
    tested = load_reports(city, version)["測試"]
    model = load_model(city, kind, "看房子" if road else "看房子_沒選路段", version)
    ans = engine.quote(model, {
        "行政區": zone, "類型": kind, "路段": road or "", "屋齡": house["age"], "坪數": house["ping"], "土地坪": house["land"],
        "樓層": house["floor"], "總樓層": house["total"], "開價": house["price"], "車位價": house["park"]})
    if not ans["可以估"]:
        st.warning(f"{ans['原因']}。")
        return "", None, None
    low, middle, high = (ans[k] * house["ping"] + house["park"] for k in ("下限", "估價", "上限"))
    said, gap = verdict(house["price"], low, high, ans["單價"], ans)
    st.subheader(f"{said}（{low:,.0f} 萬至 {high:,.0f} 萬元）{gap}。", anchor=False)
    st.markdown(f"{term('估計中間值')}約為 **{middle:,.0f} 萬元**。您填寫的開價為 {house['price']:,.0f} 萬元，"
                f"{'扣除車位後，' if house['park'] else ''}換算{term('單價')}為每坪 {ans['單價']:.1f} 萬元。"
                + (f"以上總價均含車位價格 {house['park']:,.0f} 萬元。" if house["park"] else ""))

    tried = without_road(city, kind)
    cover = tested["類型"][kind]["合理範圍命中率"] if road else tried.get("未填路段涵蓋率")
    if cover is not None:
        text = (f"參考價格區間依設計應涵蓋 {engine.RANGE[1] - engine.RANGE[0]:.0%} 的同類成交。以 2026 年{place}的成交檢驗，"
                f"實際有 {cover:.1%} 落在區間內。此為歷史檢驗結果，並非保證。")
        (st.warning if cover < engine.HIT_LOW else st.write)(text)
    if not road:
        smaller, closer = tried.get("通常會變小", False), tested_error(tested, kind, "有填") < tested_error(tested, kind, None)
        if smaller or closer:
            text = ["參考價格區間通常會縮小"] * smaller + [f"估計結果{'也' if smaller else '通常'}較準確"] * closer
            st.info(f"**填寫路段後，{'，'.join(text)}。**", icon=":material/signpost:")
    error = tested_error(tested, kind, road)
    if error > 0.10:
        st.warning(f"**本結果僅供參考**。{place}的{term('估計誤差')}為 {error:.1%}，高於 10%。")
    else:
        st.write(f"{place}的{term('估計誤差')}為 {error:.1%}。")
    notes = [zone_note(tested, zone, kind)]
    if high >= low * 2:
        notes.append(f"本次區間較寬，上限為下限的 {high / low:.1f} 倍。僅依現有條件不易判斷，建議一併考量屋況與實際位置。")
    if ans["單價"] < ans["下限"]:
        notes.append("開價偏低可能另有原因。建議您確認屋況、產權，以及車位是否計入。")
    if not ans["下限"] <= ans["單價"] <= ans["上限"] and ans["附近有類似價格"]:
        notes.append("最相似的 5 筆成交中，亦有相近的單價，可能與路段或社區行情有關。")
    for text in filter(None, notes):
        st.warning(text)

    return said, ans, model


def answer_more(ans: dict, house: dict, model: engine.Model) -> None:
    """結論下方：兩張圖、限制、最相似的成交、計算方式。"""
    st.divider()
    answer_charts(ans, house, model)
    st.info("開價通常高於最後成交價。屋況、裝潢、景觀與學區未納入計算。本結果不是估價報告，亦不預測價格漲跌。"
            "建議您搭配現場查看；如需正式估價，請諮詢不動產估價師。")
    st.markdown("**最相似的 5 筆成交**（金額不含車位）")
    comps_cards(ans["相似成交"])
    with st.expander("計算方式與限制"):
        st.markdown("1. 依屋齡、坪數、樓層、成交時間與行政區，計算各條件對單價的影響。\n"
                    "2. 於同區同類型成交中，選出條件最相近的數十筆，修正路段與社區差異，得到估計中間值。\n"
                    "3. 依過去的估計差距，訂出參考價格區間。\n"
                    "4. 條件相近的成交較少時，區間會加寬。")
        st.markdown("**最相似的 5 筆成交明細**")
        comps_table(ans["相似成交"])
        st.markdown("**估計中間值的調整過程**")
        breakdown_table(ans["拆解"])


def position_title(unit: float, low: float, high: float) -> str:
    """價格位置圖的標題：直接寫出單價和區間的關係，數字和圖上相同。"""
    unit, low, high = round(unit, 1), round(low, 1), round(high, 1)
    if unit > high:
        return f"單價為每坪 {unit:.1f} 萬元，高於參考價格區間上限 {high:.1f} 萬元"
    if unit < low:
        return f"單價為每坪 {unit:.1f} 萬元，低於參考價格區間下限 {low:.1f} 萬元"
    return f"單價為每坪 {unit:.1f} 萬元，位於參考價格區間 {low:.1f} 萬至 {high:.1f} 萬元"


def answer_charts(ans: dict, house: dict, model: engine.Model) -> None:
    """評估結果的兩張圖：價格位置圖、相似成交散布圖；電腦上左右並排，手機上下排列。"""
    left, right = st.columns(2, gap="large")
    with left:
        data = charts.position_data(ans["單價"], ans["下限"], ans["上限"], ans["估價"], ans["相似成交"], MINE)
        figure(position_title(ans["單價"], ans["下限"], ans["上限"]), charts.position_chart(data, MINE, C),
               "菱形為您的開價，色帶為參考價格區間，直線為估計中間值，圓點為相似成交的實際單價。單價乘以坪數，再加上車位價格，即為總價。", data, "萬元／坪，不含車位", "價格位置圖")
    with right:
        near = engine.similar(model, ans["目標"], engine.POOL_N)
        if ans["等效筆數"] < engine.FEW_COMPS or len(near) < charts.MIN_POINTS:
            st.markdown("**條件相近的成交不足，暫不繪製相似成交散布圖**")
            st.caption("估計結果較不穩定，請以下方的成交紀錄為主要參考。填寫路段或調整條件後，可再次評估。")
            return
        points = charts.scatter_data(near, {"屋齡": house["age"], "坪數": house["ping"], "單價": ans["單價"]}, MINE)
        deals = points[points["類別"] != MINE]
        cheaper = int((deals["單價"] < round(ans["單價"], 1)).sum())
        title = (f"{len(deals)} 筆相似成交的單價，均低於您的開價" if cheaper == len(deals) else
                 f"{len(deals)} 筆相似成交的單價，均未低於您的開價" if not cheaper else f"{len(deals)} 筆相似成交中，{cheaper} 筆的單價低於您的開價")
        figure(title, charts.scatter_chart(points, MINE, C),
               "越靠近菱形的成交，屋齡與單價越接近您的房屋。各筆的坪數與樓層不同，僅供對照。"
               + ("屋齡與單價相同的成交會重疊。" if deals.duplicated(["屋齡", "單價"]).any() else ""), points, "單價為萬元／坪，屋齡為年", "相似成交散布圖")


# ---------------------------------------------------------------------------
# 第二頁：行情走勢
# ---------------------------------------------------------------------------
def page_trend() -> None:
    """各季單價中位數與成交筆數，只呈現歷史紀錄。"""
    st.header("行情走勢", anchor=False)
    st.write(f"以下為各季成交{term('單價')}的{term('中位數')}與成交筆數。僅呈現歷史紀錄，不預測未來價格。")
    city, zone, kind = pick_place("trend")
    table = trend_of(city)
    rows = table[(table["行政區"] == zone) & (table["類型"] == kind)].reset_index(drop=True)
    place = f"{plain(city if zone in (engine.WHOLE, city) else f'{city}{zone}')}{kind}"
    drawn = rows[rows["中位數"].notna() & ~rows["未登記完"]]
    if drawn.empty:
        st.info(f"{place}各季成交均未達 {engine.QUARTER_MIN} 筆，無法繪製走勢。2016 年迄今共成交 {rows['筆數'].sum() if len(rows) else 0:,} 筆。"
                "建議您改選其他行政區或房屋類型。")
        return glossary("單價", "中位數")
    last, first = drawn.iloc[-1], drawn.iloc[0]
    ago = rows[rows["季"] == last["季"] - pd.DateOffset(years=1)]
    year_price, year_count = (ago["中位數"].iloc[0], ago["筆數"].iloc[0]) if len(ago) else (float("nan"), float("nan"))
    now = quarter(last["季"])
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{now}單價中位數", f"{last['中位數']:.1f} 萬元／坪")
    m2.metric("較一年前同季", change(last["中位數"], year_price) or "無資料可比較")
    m3.metric(f"較 {quarter(first['季'])}", change(last["中位數"], first["中位數"]))
    data = charts.trend_data(rows)
    price, count = charts.trend_charts(data, C)
    show = data[["季別", "中位數", "成交筆數", "備註"]].iloc[::-1]
    versus = change(last["中位數"], year_price)
    figure(f"{now}，{place}的單價中位數為每坪 {last['中位數']:.1f} 萬元" + (f"，較一年前同季{versus}" if versus else ""), price,
           "中位數受當季成交房屋的屋齡與面積影響，不等於同一房屋的漲跌幅度。空心點與虛線代表尚未登記完成。"
           f"單季成交未達 {engine.QUARTER_MIN} 筆者，不繪製中位數。", show, "萬元／坪", "單價走勢圖")
    versus = change(last["筆數"], year_count)
    figure(f"{now}，{place}成交 {last['筆數']:,} 筆" + (f"，較一年前同季{versus}" if versus else ""), count,
           "淺色長條代表尚未登記完成，筆數會再增加。", show[["季別", "成交筆數", "備註"]], "筆", "成交筆數圖")
    if zone == engine.WHOLE:
        compare_zones(table, kind, last["季"])
    glossary("單價", "中位數")


def compare_zones(table: pd.DataFrame, kind: str, day) -> None:
    """同一季各行政區的單價中位數與成交筆數。"""
    st.markdown(f"**各行政區比較（{quarter(day)}，{kind}）**")
    both = table[(table["類型"] == kind) & (table["行政區"] != engine.WHOLE)]
    now = both[(both["季"] == day) & both["中位數"].notna()].sort_values("中位數", ascending=False)
    year = both[both["季"] == day - pd.DateOffset(years=1)].set_index("行政區")["中位數"]
    if now.empty:
        st.write(f"本季各行政區的成交均未達 {engine.QUARTER_MIN} 筆。")
        return
    st.dataframe(pd.DataFrame({
        "行政區": now["行政區"].map(plain), "中位數": now["中位數"], "成交筆數": now["筆數"],
        "較一年前同季": [change(m, year.get(z)) or "無資料可比較" for z, m in zip(now["行政區"], now["中位數"])]}),
        hide_index=True, width="stretch", column_config={
        "中位數": st.column_config.NumberColumn("單價中位數（萬元／坪）", format="%.1f"),
        "成交筆數": st.column_config.NumberColumn(format="localized")})
    st.caption(f"未列出的行政區，本季成交未達 {engine.QUARTER_MIN} 筆。{SOURCE}")


# ---------------------------------------------------------------------------
# 更多：值得查證的成交
# ---------------------------------------------------------------------------
SIDES = {"全部": "", "低於區間": "偏低", "高於區間": "偏高"}
PRIORITY = {"全部": "", "優先查證（現有條件無法解釋）": "先查", "一般查證（已有可能原因）": "再查"}


def page_list() -> None:
    """單價明顯偏離區間的成交：地圖、清單和單筆說明。"""
    st.header("值得查證的成交", anchor=False)
    st.write(f"以下成交的{term('單價')}明顯偏離{term('參考價格區間')}，建議進一步查證。此結果不代表交易有問題。")
    city, zone, kind = pick_place("list")
    if not CITY_ROWS[city]["類型"][kind]["開放"]:
        st.info(f"**{closed_title(city, kind)}，暫不提供查證清單。**  \n{closed_reason(city, kind)}")
        return
    version = stamp(engine.PROCESSED / city)
    every, tested = load_deals(city, version), load_reports(city, version)["測試"]
    trades = every[every["類型"] == kind]
    odd = trades[trades["怪價"] != ""]
    place = plain(city if zone == engine.WHOLE else zone)
    here = trades if zone == engine.WHOLE else trades[trades["行政區"] == zone]
    rows = here[here["怪價"] != ""]
    rate = trades.groupby("行政區").agg(
        成交筆數=("代號", "size"), 列入=("怪價", lambda s: int((s != "").sum()))).reset_index()
    rate = rate[rate["成交筆數"] >= engine.MIN_ZONE]
    rate["比例"] = rate["列入"] / rate["成交筆數"]

    c, d = st.columns(2)
    side = SIDES[c.selectbox("價格方向", list(SIDES), key="side")]
    order = PRIORITY[d.selectbox("查證順序", list(PRIORITY), key="order")]
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{place}{kind}近 3 年成交", f"{len(here):,} 筆")
    m2.metric("值得查證", f"{len(rows):,} 筆")
    m3.metric("其中優先查證", f"{(rows['查證順序'] == '先查').sum():,} 筆", help="車位、坪數、樓層、屋齡與備註均無法解釋價差的成交。")
    if zone not in (engine.WHOLE, city):
        share = rate.set_index("行政區")["比例"].get(zone)
        if share is None:
            st.warning(f"{plain(zone)}{kind}可供比較的成交未達 {engine.MIN_ZONE} 筆，暫不列入。")
        elif share >= NOISY:
            st.warning(f"{plain(zone)}有 {share:.1%} 的成交列入清單，高於{plain(city)}整體的 {len(odd) / len(trades):.1%}。"
                       "此區成交較少且價差較大，誤列的可能性較高。")
    if zone_note(tested, zone, kind):
        st.warning(zone_note(tested, zone, kind))

    rows = rows[rows["怪價"] == side] if side else rows
    rows = rows[rows["查證順序"] == order] if order else rows
    rows = rows.reindex(rows["強度"].abs().sort_values(ascending=False).index)
    rows = rows.sort_values("查證順序", key=lambda s: s != "先查", kind="stable").reset_index(drop=True)

    if city in ONE_ZONE:
        right = st.container()
        right.caption(f"官方資料未載明{city}的行政區，因此不繪製地圖。")
    else:
        left, right = st.columns([1, 2])
        with left:
            top = rate.loc[rate["比例"].idxmax()]
            table = rate.sort_values("比例", ascending=False)
            figure(f"{plain(top['行政區'])}列入清單的比例最高，為 {top['比例']:.1%}", charts.district_map(load_towns(city), rate, zone, C),
                   f"粗框為目前選取的行政區。成交未達 {engine.MIN_ZONE} 筆者不著色。官方資料未提供座標，地圖僅呈現至行政區。",
                   pd.DataFrame({"行政區": table["行政區"].map(plain), "成交筆數": table["成交筆數"], "列入筆數": table["列入"],
                                 "列入比例": [f"{v:.1%}" for v in table["比例"]]}), "列入筆數占成交筆數的比例", "地圖")
    with right:
        st.markdown("**成交清單**　請點選一列查看說明")
        st.caption(f"「優先」為現有條件無法解釋價差的成交，「一般」為已有可能原因的成交。差距以{term('估計中間值')}為基準。")
        if rows.empty:
            st.info("目前的篩選條件下，沒有符合的成交。建議您調整價格方向或查證順序。")
            return
        view = rows.assign(行政區=rows["行政區"].map(plain), 成交年月=rows["交易日"].map(year_month), 區間=[
            f"{lo:.1f} 至 {hi:.1f}" for lo, hi in zip(rows["下限"], rows["上限"])], 差距=rows["偏離"] * 100,
            原因=rows["原因"].map(reason_names), 順序=rows["查證順序"].map(ORDERS))
        cols = ["順序", *(["行政區"] if zone == engine.WHOLE else []), "路段", "成交年月", "單價", "區間", "差距", "原因"]
        picked = st.dataframe(
            view[cols], hide_index=True, width="stretch", height=400, on_select="rerun", selection_mode="single-row",
            key=f"table_{city}_{zone}_{kind}_{side}_{order}", column_config={
                "順序": st.column_config.TextColumn("查證順序"),
                "單價": st.column_config.NumberColumn(charts.UNIT, format="%.1f"),
                "區間": st.column_config.TextColumn("參考價格區間（萬元／坪）"),
                "差距": st.column_config.NumberColumn("與估計中間值差距", format="%+.0f%%"),
                "原因": st.column_config.TextColumn("可能原因")})
    chosen = picked.selection.rows
    show_one(city, trades, rows.iloc[chosen[0] if chosen and chosen[0] < len(rows) else 0])

    roads = rows["路段"].value_counts()
    if roads.max() >= 2:
        with st.expander("查看重複出現的路段"):
            st.dataframe(roads[roads >= 2].head(15).rename_axis("路段").reset_index(name="列入筆數"), hide_index=True, width="stretch")
    glossary("單價", "參考價格區間", "估計中間值")


def show_one(city: str, trades: pd.DataFrame, row: pd.Series) -> None:
    """說明一筆成交：差距、可能原因、最相似的 5 筆。"""
    st.divider()
    side = "低於" if row["偏離"] < 0 else "高於"
    st.subheader(f"{plain(row['行政區'])}{row['路段']}{row['類型']}：單價{side}估計中間值 {abs(row['偏離']):.0%}", anchor=False)
    st.write(f"{year_month(row['交易日'])} 成交，屋齡 {row['屋齡']:.0f} 年，{row['坪數']:.1f} 坪（不含車位），{floor_text(row)}。"
             f"房價 {row['房價']:,.0f} 萬元" + (f"，另有車位 {row['車位價']:,.0f} 萬元。" if row["有車位"] else "。"))
    model = load_model(city, row["類型"], "清單", stamp(engine.PROCESSED / city))
    target = trades[trades["代號"] == row["代號"]]
    near = engine.similar(model, target)
    data = charts.position_data(row["單價"], row["下限"], row["上限"], row["估價"], near, "本筆成交")
    figure(position_title(row["單價"], row["下限"], row["上限"]), charts.position_chart(data, "本筆成交", C),
           "菱形為本筆成交，色帶為參考價格區間，直線為估計中間值，圓點為相似成交的實際單價。", data, "萬元／坪，不含車位", "價格位置圖")
    st.markdown("**可能原因**")
    found = engine.reasons(row, near, engine.Reference.build(load_deals(city, stamp(engine.PROCESSED / city)))) or [engine.NO_REASON]
    st.markdown("\n".join(f"- {text}。" for _, text in found))
    st.markdown("**最相似的 5 筆成交**")
    comps_table(near)
    with st.expander("估計中間值的調整過程"):
        breakdown_table(engine.breakdown(model, target))


# ---------------------------------------------------------------------------
# 更多：準確度檢驗
# ---------------------------------------------------------------------------
def grade_cell(r: dict) -> str:
    """一種類型的檢驗結論，寫成表格裡的一格。"""
    error = f"，{r['工具誤差']:.1%}" if r["工具誤差"] is not None else ""
    return f"{GRADES[r['程度']]}{error}" if r["開放"] else f"暫不提供（{GRADES[r['程度']]}{error}）"


def page_trust() -> None:
    """各縣市與單一縣市的檢驗結果。"""
    st.header("準確度檢驗", anchor=False)
    opened = [r["縣市"] for r in INDEX["縣市"] if any(t["開放"] for t in r["類型"].values())]
    st.markdown(f"**已檢驗 {len(INDEX['縣市'])} 個縣市，其中 {len(opened)} 個可提供價格評估。**")
    st.write(f"各縣市分別檢驗：以 2025 年底前 {INDEX['用幾年'] or 10} 年的成交建立模型，估計 2026 年的成交，再與實際成交價比較。"
             f"估計結果優於當地行情，才提供價格評估。以下以{term('估計誤差')}呈現。")
    kind = st.radio("房屋類型", engine.TYPES, key="error_kind", format_func=KINDS.get, horizontal=True)
    data = charts.error_data(INDEX["縣市"], kind)
    good = int((data["估計誤差"] <= 10).sum())
    skipped = [plain(r["縣市"]) for r in INDEX["縣市"] if r["類型"][kind]["工具誤差"] is None]
    figure(f"{kind}：{len(data)} 個完成檢驗的縣市中，{good} 個的估計誤差在 10% 以內", charts.error_chart(data, C),
           "長條越短越準確，虛線為 10%。灰色為暫不提供評估的縣市，原因為未優於當地行情，或區間涵蓋不足。數字為填寫路段的結果；未填路段時，多數地區的估計誤差較高。"
           + (f"成交未達 {engine.MIN_TEST} 筆而未檢驗的縣市：{'、'.join(skipped)}。" if skipped else ""), data, "%", "估計誤差圖")
    with st.expander("查看各縣市、各類型的檢驗結論"):
        st.dataframe(pd.DataFrame([{"縣市": plain(r["縣市"]), **{t: grade_cell(r["類型"][t]) for t in engine.TYPES}} for r in INDEX["縣市"]]),
                     hide_index=True, width="stretch", height=815)
        st.caption("「誤差較低」為 10% 以內，「可供參考」為 10% 至 15%，「僅供初步參考」為超過 15%。")

    st.divider()
    city = choose(st, "trust", "city", "請選擇縣市", list(engine.CITIES), FIRST_CITY, format_func=plain) or FIRST_CITY
    report = load_reports(city, stamp(engine.PROCESSED / city))
    tested, verified = report["測試"], report["驗證"]
    st.subheader(f"{plain(city)}的檢驗結果", anchor=False)
    names = ("估計誤差", "單價", "中位數", "參考價格區間")
    if not tested["測試筆數"]:
        st.info(f"{plain(city)} 2026 年各類型的成交均未達 {engine.MIN_TEST} 筆，無法確認準確度，因此暫不提供價格評估。")
        return glossary("估計誤差")
    st.write(f"以 {tested['建模筆數']:,} 筆歷史成交建立模型，檢驗 {tested['測試筆數']:,} 筆成交（{tested['測試期間'][0]} 至 {tested['測試期間'][1]}）。"
             f"比較基準為該區成交{term('單價')}的{term('中位數')}。「落在區間內」指實際成交落在{term('參考價格區間')}內的比例，設計值為 90%。")
    st.dataframe(pd.DataFrame([{
        "類型": t, "檢驗筆數": r["筆數"], "估計誤差": r["採用版"]["模型誤差"] * 100, "未填路段": r["指定版"]["模型誤差"] * 100,
        "近 3 年中位數": r["採用版"]["中位數誤差"] * 100, "近 1 年中位數": r["對近12月中位數"]["中位數誤差"] * 100,
        "落在區間內": r["合理範圍命中率"] * 100, "結論": grade_cell(CITY_ROWS[city]["類型"][t])}
        for t, r in tested["類型"].items() if t != "全部" and "採用版" in r]), hide_index=True, width="stretch", column_config={
            "檢驗筆數": st.column_config.NumberColumn(format="localized"),
            "估計誤差": st.column_config.NumberColumn(format="%.1f%%"),
            "未填路段": st.column_config.NumberColumn("估計誤差（未填路段）", format="%.1f%%"),
            "近 3 年中位數": st.column_config.NumberColumn("採近 3 年中位數的誤差", format="%.1f%%"),
            "近 1 年中位數": st.column_config.NumberColumn("採近 1 年中位數的誤差", format="%.1f%%"),
            "落在區間內": st.column_config.NumberColumn(format="%.1f%%")})
    few = [f"{t} {r['筆數']} 筆" for t, r in tested["類型"].items() if t != "全部" and "採用版" not in r]
    if few:
        st.caption(f"成交不足而未檢驗的類型：{'、'.join(few)}。")
    if city in ONE_ZONE:
        st.caption(f"官方資料未載明{city}的行政區，比較基準為全市中位數，較其他縣市寬鬆。")
    if tested["行政區"] and city not in ONE_ZONE:
        with st.expander("查看各行政區的檢驗結果"):
            z = pd.DataFrame(tested["行政區"]).sort_values(["類型", "模型誤差"])
            st.dataframe(pd.DataFrame({
                "行政區": z["行政區"].map(plain), "類型": z["類型"], "檢驗筆數": z["測試筆數"], "估計誤差": z["模型誤差"] * 100,
                "中位數誤差": z["中位數誤差"] * 100, "落在區間內": z["合理範圍命中率"] * 100,
                "結論": ["優於當地行情" if a < b else "未優於當地行情" for a, b in zip(z["模型誤差"], z["中位數誤差"])]}),
                hide_index=True, width="stretch", height=300, column_config={
                "估計誤差": st.column_config.NumberColumn(format="%.1f%%"),
                "中位數誤差": st.column_config.NumberColumn("採近 3 年中位數的誤差", format="%.1f%%"),
                "落在區間內": st.column_config.NumberColumn(format="%.1f%%")})
    if verified:
        rel, fake = verified["特殊關係"], verified["假怪價"]
        st.markdown("**異常價格的辨識能力**")
        if "一般成交" in rel:
            a, b = rel["特殊關係"], rel["一般成交"]
            st.write(f"官方備註載明親友、員工等特殊關係的成交共 {a['筆數']:,} 筆，未納入模型。其中 {a['偏低'] + a['偏高']:.1%} 列入查證清單，"
                     f"一般成交為 {b['偏低'] + b['偏高']:.1%}。")
        st.write(f"另以 {fake['總共']} 筆人工調整價格的成交檢驗，辨識出 {fake['抓到']} 筆。{fake['對照組']} 筆未調整的成交中，誤列 {fake['誤標']} 筆。")
        with st.expander("查看各種調整方式的辨識結果"):
            st.dataframe(pd.DataFrame([{"調整方式": FAKES.get(k, k), "檢驗筆數": v["造了"], "辨識筆數": v["抓到"], "僅採中位數可辨識": v["中位數法抓到"]}
                                       for k, v in fake["各種"].items()]), hide_index=True, width="stretch")
    glossary(*names)


# ---------------------------------------------------------------------------
# 更多：資料來源與處理方式
# ---------------------------------------------------------------------------
def page_data() -> None:
    """資料來源、授權，以及未採用的成交與原因。"""
    st.header("資料來源與處理方式", anchor=False)
    st.write(f"資料來源為{engine.SOURCE}，僅採用「不動產買賣」檔，不含預售屋與租賃。行情走勢自 2016 年起；"
             f"價格評估採用 {INDEX['估價資料起'][:7]} 之後的成交。資料登記至 {DATA_END:%Y-%m-%d}。")
    st.markdown("**資料授權**")
    st.markdown(engine.credits(INDEX["下載日期"]))
    st.markdown("**未採用的成交與原因**")
    st.write(f"計算{term('單價')}前，均先扣除車位的價格與坪數。無法扣除者不採用。")
    city = choose(st, "data", "city", "請選擇縣市", list(engine.CITIES), FIRST_CITY, format_func=plain) or FIRST_CITY
    log = load_reports(city, stamp(engine.PROCESSED / city))["清洗"]
    st.dataframe(pd.DataFrame({"處理步驟": [CLEANING[s][0] for s in log["步驟"]], "排除筆數": log["刪掉幾筆"], "保留筆數": log["剩下幾筆"],
                               "原因": [CLEANING[s][1] for s in log["步驟"]]}), hide_index=True, width="stretch", height=650, column_config={
        "原因": st.column_config.TextColumn(width="large"),
        "排除筆數": st.column_config.NumberColumn(format="localized"),
        "保留筆數": st.column_config.NumberColumn(format="localized")})


MORE = {"值得查證的成交": page_list, "準確度檢驗": page_trust, "資料來源與處理方式": page_data}


def page_more() -> None:
    """其他三頁收在一起，選到哪一頁才計算哪一頁。"""
    st.session_state.setdefault("more", st.session_state.get("keep_more", "準確度檢驗"))
    pick = st.radio("請選擇項目", list(MORE), key="more", horizontal=True)
    st.session_state["keep_more"] = pick
    MORE[pick]()


# ---------------------------------------------------------------------------
# 主畫面
# ---------------------------------------------------------------------------
st.title("台灣房價助手", anchor=False)
PAGES = {"房屋開價評估": page_check, "行情走勢": page_trend, "更多": page_more}
for tab, page in zip(st.tabs(list(PAGES), on_change="rerun", key="tab"), PAGES.values()):
    if tab.open:  # 只計算打開的那一頁，切換才不會慢
        with tab:
            page()
st.divider()
st.caption(f"{engine.DISCLAIMER}　資料來源：{engine.SOURCE}。")
