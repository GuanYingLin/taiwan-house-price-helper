"""圖表：每個函式先整理出「要畫的數字」，圖和旁邊的數字表用的是同一份，所以一定相同。

顏色固定跟著對象走：橘色是您的房屋（或被說明的那一筆），藍色是成交，灰色是背景。橘、藍已用色盲與對比檢查過。
"""
from __future__ import annotations

import altair as alt
import pandas as pd

from wording import plain, quarter, year_month

DARK = {"deal": "#0EA5E9", "mine": "#EA580C", "ink": "#F9FAFB", "muted": "#9CA3AF", "line": "#374151", "page": "#111827",
        "card": "#1F2937", "band": "#4B5563", "bar": "#6B7280", "soft": "#374151", "ramp": ["#1757ac", "#cde2fb"]}
LIGHT = {"deal": "#0284C7", "mine": "#C2410C", "ink": "#111827", "muted": "#6B7280", "line": "#D1D5DB", "page": "#FFFFFF",
         "card": "#F3F4F6", "band": "#D1D5DB", "bar": "#7F8895", "soft": "#D1D5DB", "ramp": ["#cde2fb", "#1757ac"]}
UNIT = "單價（萬元／坪）"
POINT_FIELDS = ["路段", "成交年月", "坪數", "屋齡", "單價"]  # 圖上的成交只放這幾欄，都取整，不放樓層、總價和完整日期
MIN_POINTS = 10  # 相似成交不到這個筆數，就不畫散布圖
NEAR_NAME, OTHER_NAME = "最相似的 5 筆成交", "其他相似成交"


# ---------------------------------------------------------------------------
# 要畫的數字
# ---------------------------------------------------------------------------
def deal_points(near: pd.DataFrame) -> pd.DataFrame:
    """把成交整理成可以放在圖上的欄位：路段、年月、坪數與屋齡取整數、單價取一位小數。"""
    return pd.DataFrame({"路段": near["路段"].to_numpy(), "成交年月": [year_month(d) for d in near["交易日"]],
                         "坪數": near["坪數"].round().astype(int).to_numpy(), "屋齡": near["屋齡"].round().astype(int).to_numpy(),
                         "單價": near["單價"].astype(float).round(1).to_numpy()})[POINT_FIELDS]


def position_data(price: float, low: float, high: float, middle: float, near: pd.DataFrame, label: str) -> pd.DataFrame:
    """價格位置圖的所有數字：區間上下限、估計中間值、這一間，以及最相似的 5 筆成交。"""
    rows = [("參考價格區間下限", low, ""), ("估計中間值", middle, ""), ("參考價格區間上限", high, ""), (label, price, "")]
    rows = [(name, round(float(value), 1), note) for name, value, note in rows]
    rows += [(NEAR_NAME, p.單價, f"{p.路段}，{p.成交年月}") for p in deal_points(near).itertuples()]
    return pd.DataFrame(rows, columns=["項目", "單價", "說明"])


def scatter_data(near: pd.DataFrame, house: dict, label: str, top: int = 5) -> pd.DataFrame:
    """散布圖的所有數字：每筆相似成交，加上您的房屋（屋齡、坪數、單價）。"""
    points = deal_points(near)
    points.insert(0, "類別", [NEAR_NAME if i < top else OTHER_NAME for i in range(len(points))])
    mine = {"類別": label, "路段": "", "成交年月": "", "坪數": round(house["坪數"]), "屋齡": round(house["屋齡"]),
            "單價": round(float(house["單價"]), 1)}
    return pd.concat([points, pd.DataFrame([mine])], ignore_index=True)


def trend_data(rows: pd.DataFrame) -> pd.DataFrame:
    """走勢圖的所有數字：每季單價中位數、成交筆數和備註。"""
    return pd.DataFrame({
        "季": rows["季"].to_numpy(), "季別": [quarter(d) for d in rows["季"]], "中位數": rows["中位數"].astype(float).round(1).to_numpy(),
        "成交筆數": rows["筆數"].astype(int).to_numpy(), "未完成": rows["未登記完"].astype(bool).to_numpy(),
        "備註": ["尚未登記完成" if u else "成交不足，不計算中位數" if pd.isna(m) else "—" for u, m in zip(rows["未登記完"], rows["中位數"])]})


def error_data(cities: list[dict], kind: str) -> pd.DataFrame:
    """各縣市估計誤差圖的所有數字，由低到高；沒有檢驗的縣市不放。"""
    rows = [{"縣市": plain(r["縣市"]), "估計誤差": round(r["類型"][kind]["工具誤差"] * 100, 1),
             "價格評估": "提供" if r["類型"][kind]["開放"] else "暫不提供"} for r in cities if r["類型"][kind]["工具誤差"] is not None]
    return pd.DataFrame(rows, columns=["縣市", "估計誤差", "價格評估"]).sort_values("估計誤差", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 圖
# ---------------------------------------------------------------------------
def _side(value: float, low: float, high: float) -> str:
    """文字靠哪一邊才不會超出圖的邊緣。"""
    at = (value - low) / (high - low)
    return "left" if at < 0.25 else "right" if at > 0.75 else "center"


def _stack(values: list[float], close: float) -> list[int]:
    """單價幾乎相同的圓點往下疊，免得看起來少一筆；回傳每一點在第幾層。"""
    levels: list[tuple[int, float]] = []
    for value in values:
        level = 0
        while any(at == level and abs(value - other) < close for at, other in levels):
            level += 1
        levels.append((level, value))
    return [level for level, _ in levels]


def position_chart(data: pd.DataFrame, label: str, c: dict) -> alt.LayerChart:
    """價格位置圖：色帶是參考價格區間，直線是估計中間值，菱形是這一間，圓點是最相似的 5 筆成交。"""
    value = data.drop_duplicates("項目").set_index("項目")["單價"]
    low, high, middle, price = (float(value[k]) for k in ("參考價格區間下限", "參考價格區間上限", "估計中間值", label))
    pad = max((data["單價"].max() - data["單價"].min()) * 0.06, 0.5)
    left, right = float(data["單價"].min() - pad), float(data["單價"].max() + pad)
    deals = data[data["項目"] == NEAR_NAME].rename(columns={"單價": "值"})
    layer = _stack(deals["值"].tolist(), (right - left) * 0.035)
    deals = deals.assign(高=[132 + 17 * n for n in layer])
    bottom = 158 + 17 * max(layer, default=0)
    x = alt.X("值:Q", title=UNIT, scale=alt.Scale(domain=[left, right], nice=False), axis=alt.Axis(grid=False, tickCount=6))
    y = alt.Y("高:Q", axis=None, scale=alt.Scale(domain=[bottom + 14, 0], nice=False))  # 只是排版用的高度，不是數值

    def one(**row):
        """只有一列的小表。"""
        return alt.Chart(pd.DataFrame([row]))

    def words(text, at, height, **more):
        """在某個價格旁邊寫字。"""
        return one(值=at, 高=height, 字=text).mark_text(align=_side(at, left, right), color=c["ink"], fontSize=13, **more).encode(
            x=x, y=y, text="字:N")

    tip = [alt.Tooltip("名稱:N", title="項目"), alt.Tooltip("值:Q", format=".1f", title=UNIT)]
    band = one(值=low, 到=high, 高=38, 底=58, 名稱=f"參考價格區間 {low:.1f} 至 {high:.1f}").mark_rect(color=c["band"], cornerRadius=4).encode(
        x=x, x2="到:Q", y=y, y2="底:Q", tooltip=[alt.Tooltip("名稱:N", title="項目")])
    edges = alt.Chart(pd.DataFrame({"值": [low, high], "高": 38, "底": 58})).mark_rule(color=c["muted"], strokeWidth=2).encode(
        x=x, y=y, y2="底:Q")  # 色帶顏色淡，兩端加線才看得清楚界限
    line = one(值=middle, 高=32, 底=68, 名稱="估計中間值").mark_rule(color=c["ink"], strokeWidth=2).encode(x=x, y=y, y2="底:Q", tooltip=tip)
    mine = one(值=price, 高=48, 名稱=label).mark_point(shape="diamond", filled=True, size=260, color=c["mine"], opacity=1,
                                                   stroke=c["page"], strokeWidth=2).encode(x=x, y=y, tooltip=tip)
    dots = alt.Chart(deals).mark_circle(size=130, color=c["deal"], opacity=1, stroke=c["page"], strokeWidth=2).encode(
        x=x, y=y, tooltip=[alt.Tooltip("說明:N", title="成交"), alt.Tooltip("值:Q", format=".1f", title=UNIT)])
    name = one(值=left, 高=bottom, 字=f"{NEAR_NAME}（圓點）").mark_text(align="left", color=c["ink"], fontSize=13).encode(x=x, y=y, text="字:N")
    return alt.layer(band, edges, line, mine, dots, words(f"{label} {price:.1f}", price, 16, fontWeight=600),
                     words(f"估計中間值 {middle:.1f}", middle, 82), words(f"參考價格區間 {low:.1f} 至 {high:.1f}", (low + high) / 2, 102),
                     name).properties(height=bottom + 80)


def scatter_chart(data: pd.DataFrame, label: str, c: dict) -> alt.LayerChart:
    """相似成交散布圖：橫軸屋齡、縱軸單價；實心圓最相似、空心圓其他、菱形是您的房屋。"""
    ages = data["屋齡"]
    gap = max((ages.max() - ages.min()) * 0.08, 1)
    left, right = max(float(ages.min() - gap), -1), float(ages.max() + gap)
    x = alt.X("屋齡:Q", title="屋齡（年）", scale=alt.Scale(domain=[left, right], nice=False), axis=alt.Axis(tickMinStep=1, tickCount=6, grid=False))
    y = alt.Y("單價:Q", title=UNIT, scale=alt.Scale(zero=False, padding=18), axis=alt.Axis(tickCount=5))
    order = [label, NEAR_NAME, OTHER_NAME]
    legend = alt.Legend(title=None, orient="bottom", columns=2, labelLimit=220, symbolSize=110, symbolStrokeWidth=1.8)
    tips = [alt.Tooltip("類別:N"), alt.Tooltip("路段:N"), alt.Tooltip("成交年月:N"), alt.Tooltip("坪數:Q"),
            alt.Tooltip("屋齡:Q", title="屋齡（年）"), alt.Tooltip("單價:Q", format=".1f", title=UNIT)]

    def points(name, size):
        """畫一類的點；重要的那一類後畫，才會在上面。"""
        return alt.Chart(data[data["類別"] == name]).mark_point(size=size, strokeWidth=1.8, opacity=1).encode(
            x=x, y=y, fill=alt.Fill("類別:N", scale=alt.Scale(domain=order, range=[c["mine"], c["deal"], c["page"]]), legend=legend),
            stroke=alt.Stroke("類別:N", scale=alt.Scale(domain=order, range=[c["mine"], c["deal"], c["muted"]]), legend=legend),
            shape=alt.Shape("類別:N", scale=alt.Scale(domain=order, range=["diamond", "circle", "circle"]), legend=legend))

    touch = alt.Chart(data).mark_circle(size=480, opacity=0.001).encode(x=x, y=y, tooltip=tips)  # 游標比較好碰到
    mine = data[data["類別"] == label].assign(字=lambda d: [f"{label} {v:.1f}" for v in d["單價"]])
    above = float(mine["單價"].iloc[0]) >= data["單價"].median()
    place = dict(align=_side(float(mine["屋齡"].iloc[0]), left, right), dy=-18 if above else 20, fontSize=13, fontWeight=600)
    clear = alt.Chart(mine).mark_text(stroke=c["page"], strokeWidth=5, **place).encode(x=x, y=y, text="字:N")  # 墊底色，字才不會和點疊在一起
    text = alt.Chart(mine).mark_text(color=c["ink"], **place).encode(x=x, y=y, text="字:N")
    return alt.layer(points(OTHER_NAME, 70), points(NEAR_NAME, 100), points(label, 230), clear, text, touch).properties(height=360)


def trend_charts(data: pd.DataFrame, c: dict) -> tuple[alt.LayerChart, alt.LayerChart]:
    """上下兩張圖：每季單價中位數（折線）、每季成交筆數（長條）。各用各的縱軸。"""
    df = data.assign(顏色=[c["soft"] if u else c["bar"] for u in data["未完成"]], 到=data["季"] + pd.DateOffset(days=78))
    done = df[~df["未完成"]]
    tail = df.iloc[max(len(done) - 1, 0):]  # 最後一個完整的季，連到尚未登記完成的季，用虛線
    x = alt.X("季:T", title=None, scale=alt.Scale(domain=[df["季"].min(), df["季"].max() + pd.DateOffset(months=3)]),
              axis=alt.Axis(format="%Y", tickCount="year", labelOverlap=True, grid=False))
    tips = [alt.Tooltip("季別:N"), alt.Tooltip("中位數:Q", format=".1f", title="單價中位數（萬元／坪）"),
            alt.Tooltip("成交筆數:Q", format=","), alt.Tooltip("備註:N")]
    y = alt.Y("中位數:Q", title=UNIT, scale=alt.Scale(zero=False, padding=16), axis=alt.Axis(minExtent=48, maxExtent=48, tickCount=5))
    hover = alt.selection_point(fields=["季"], nearest=True, on="pointerover", empty=False)
    line = alt.Chart(done).mark_line(color=c["deal"], strokeWidth=2).encode(x=x, y=y)
    dash = alt.Chart(tail).mark_line(color=c["deal"], strokeWidth=2, strokeDash=[4, 4]).encode(x=x, y=y)
    dots = alt.Chart(df).mark_point(filled=True, color=c["deal"], opacity=1, size=28).encode(
        x=x, y=y, size=alt.condition(hover, alt.value(110), alt.value(28)))
    open_dot = alt.Chart(df[df["未完成"]]).mark_point(
        fill=c["page"], stroke=c["deal"], strokeWidth=2, size=80, opacity=1).encode(x=x, y=y)
    note = open_dot.mark_text(text="尚未登記完成", dx=8, dy=20, align="right", color=c["ink"], fontSize=12).encode(x=x, y=y)
    rule = alt.Chart(df).mark_rule(strokeWidth=14, opacity=0.001).encode(x=x, tooltip=tips).add_params(hover)
    price = alt.layer(line, dash, dots, open_dot, note, rule).properties(height=280)
    y2 = alt.Y("成交筆數:Q", title="成交筆數", axis=alt.Axis(minExtent=48, maxExtent=48, tickCount=3, format=",d"))
    bars = alt.Chart(df).mark_rect(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=x, x2="到:T", y=y2, y2=alt.datum(0), color=alt.Color("顏色:N", scale=None), tooltip=tips)
    return price, alt.layer(bars).properties(height=130)


def error_chart(data: pd.DataFrame, c: dict) -> alt.LayerChart:
    """各縣市估計誤差的長條圖，由低到高；虛線是 10%。暫不提供評估的縣市用灰色，名稱旁也寫明。"""
    df = data.assign(名稱=[n if s == "提供" else f"{n}（暫不提供）" for n, s in zip(data["縣市"], data["價格評估"])],
                     字=[f"{v:.1f}%" for v in data["估計誤差"]])
    end = max(float(df["估計誤差"].max()) * 1.15, 12)
    x = alt.X("估計誤差:Q", title="估計誤差（%）", scale=alt.Scale(domain=[0, end], nice=False), axis=alt.Axis(tickCount=5, orient="top"))
    y = alt.Y("名稱:N", title=None, sort=list(df["名稱"]), axis=alt.Axis(labelLimit=170, ticks=False, domain=False))
    color = alt.Color("價格評估:N", scale=alt.Scale(domain=["提供", "暫不提供"], range=[c["deal"], c["bar"]]),
                      legend=alt.Legend(title="價格評估", orient="bottom"))
    bars = alt.Chart(df).mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=x, y=y, color=color, tooltip=["縣市:N", alt.Tooltip("估計誤差:Q", format=".1f", title="估計誤差（%）"), "價格評估:N"])
    text = alt.Chart(df).mark_text(align="left", dx=5, color=c["ink"], fontSize=12).encode(x=x, y=y, text="字:N")
    clear = alt.Chart(df).mark_text(align="left", dx=5, stroke=c["page"], strokeWidth=5, fontSize=12).encode(x=x, y=y, text="字:N")  # 數字後面墊底色，虛線才不會穿過去
    limit = alt.Chart(pd.DataFrame({"估計誤差": [10]})).mark_rule(color=c["muted"], strokeWidth=1.5, strokeDash=[6, 4]).encode(x=x)
    return alt.layer(limit, bars, clear, text).properties(height=alt.Step(26))


def district_map(towns: dict, rate: pd.DataFrame, selected: str, c: dict) -> alt.LayerChart:
    """行政區地圖：顏色越明顯，列入查證清單的比例越高；粗框是選取的行政區。"""
    known = rate.set_index("行政區")
    shapes = []
    for town in towns["features"]:
        name = town["properties"]["行政區"]
        info = known.loc[name] if name in known.index else None
        shapes.append({"type": "Feature", "geometry": town["geometry"], "zone": plain(name), "picked": name == selected,
                       "deals": int(info["成交筆數"]) if info is not None else None,
                       "odd": int(info["列入"]) if info is not None else None,
                       "share": float(info["比例"]) if info is not None else None})

    def layer(rows):
        """把一批行政區變成可以畫的形狀。"""
        return alt.Chart(alt.Data(values=rows))

    tips = [alt.Tooltip("zone:N", title="行政區"), alt.Tooltip("deals:Q", format=",", title="成交筆數"),
            alt.Tooltip("odd:Q", format=",", title="列入筆數"), alt.Tooltip("share:Q", format=".1%", title="列入比例")]
    empty = layer([r for r in shapes if r["share"] is None]).mark_geoshape(
        fill=c["card"], stroke=c["line"], strokeWidth=1).encode(tooltip=[tips[0]])
    fill_in = layer([r for r in shapes if r["share"] is not None]).mark_geoshape(stroke=c["page"], strokeWidth=1.5).encode(
        color=alt.Color("share:Q", title="列入比例", scale=alt.Scale(range=c["ramp"]),
                        legend=alt.Legend(format=".0%", orient="bottom", gradientLength=180, tickCount=4)), tooltip=tips)
    ring = layer([r for r in shapes if r["picked"]]).mark_geoshape(filled=False, stroke=c["ink"], strokeWidth=3)
    return alt.layer(empty, fill_in, ring).project(type="identity").properties(height=380).configure_view(strokeWidth=0)
