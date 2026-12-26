"""台灣房價助手：計算引擎。

只放計算與判斷規則，不含畫面程式，方便單獨測試。
做法是不動產估價常用的「比較法」：找同區、同類型、條件最像的成交，調整差異後估出合理單價範圍，
再看實際成交離這個範圍多遠。離很遠只代表「值得查」，不代表交易有問題。
單位：面積用坪、總價用萬元、單價用萬元／坪；比例以小數表示（0.35 = 35%）。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# 固定設定
# ---------------------------------------------------------------------------
SQM_PER_PING = 3.305785  # 1 坪 = 3.305785 平方公尺
TREND_START = pd.Timestamp("2016-01-01")  # 走勢從這天開始
WHOLE = "全部行政區"  # 走勢表裡代表整個縣市
CITIES = {  # 縣市：官方檔名的英文代碼
    "臺北市": "A", "新北市": "F", "基隆市": "C", "桃園市": "H", "新竹市": "O", "新竹縣": "J", "苗栗縣": "K",
    "臺中市": "B", "彰化縣": "N", "南投縣": "M", "雲林縣": "P", "嘉義市": "I", "嘉義縣": "Q", "臺南市": "D",
    "高雄市": "E", "屏東縣": "T", "宜蘭縣": "G", "花蓮縣": "U", "臺東縣": "V", "澎湖縣": "X", "金門縣": "W", "連江縣": "Z"}
TYPES = ("大樓", "公寓", "透天")
TYPE_OF = {"住宅大樓": "大樓", "華廈": "大樓", "公寓": "公寓", "透天厝": "透天"}  # 華廈是 10 層以下的電梯大樓，併入大樓
QUARTER_MIN = 20  # 某季不到這個筆數，就不畫中位數
UNSETTLED_MONTHS = 2  # 資料最後日期往前幾個月內，還沒登記完
MIN_PING = 5  # 小於這個坪數多半是只買到一部分持分
HOME_USES = ("住家用", "住商用", "住工用", "住辦用", "住商辦用", "國民住宅")
SOURCE = "內政部不動產成交案件實際資訊（plvr.land.moi.gov.tw）"
OPEN_LICENSE = "https://data.gov.tw/license"
DISCLAIMER = ("本工具僅整理歷史成交資料，不是估價報告，不預測價格漲跌，亦不提供投資建議。列入查證清單不代表交易有問題。"
              "作成決定前，請自行查證，或諮詢不動產估價師。")



def credits(fetched: str) -> str:
    """資料從哪裡來、依什麼授權使用（政府資料開放授權條款要求標示）；fetched 是下載日期。"""
    year = fetched[:4]
    terms = f"此開放資料依[政府資料開放授權條款－第1版]({OPEN_LICENSE})進行公眾釋出，使用者於遵守本條款各項規定之前提下，得利用之。"
    return (f"- **成交資料**：內政部地政司，{year}，[本期發布之不動產買賣實價登錄批次資料](https://data.gov.tw/dataset/25119)，"
            f"和同一來源[內政部不動產成交案件實際資訊資料供應系統](https://plvr.land.moi.gov.tw/DownloadOpenData)的往期資料。"
            f"下載日期：{fetched}。{terms}\n"
            f"- **行政區界線**：[taiwan-atlas](https://github.com/dkaoster/taiwan-atlas) 2021.9.20 版（MIT 授權，Copyright (c) 2020 Daniel Kao），"
            f"整理自內政部國土測繪中心[鄉鎮市區界線(TWD97經緯度)](https://data.gov.tw/dataset/7441)。{terms}\n"
            "- 本工具已清洗、篩選並重新計算上述資料。結果不代表內政部意見，內政部亦未推薦或核准本工具。")


# 備註分類。「關係」＝官方勾選的特殊關係，留給驗證用；「特殊」＝價格本來就不能跟一般成交比
RELATION = r"親友、員工、共有人或其他特殊關係|二親等|親屬|夫妻|配偶間|父子|父女|母子|母女|兄弟|姊妹|兄妹|姐弟"
SPECIAL = {
    "債務抵償": r"債權債務|債務抵償|抵債|抵償",
    "急買急賣": r"急買急賣|急售|急賣",
    "瑕疵": r"瑕疵|凶宅|非自然|海砂|輻射|漏水|傾斜",
    "合建或都更": r"合建|都更|都市更新|重建|重劃|續建",
    "政府或協議價購": r"政府機關|協議價購|徵收|標售|公開標",
    "毛胚屋": r"毛胚",
    "只賣持分": r"持分",
    "養生宅": r"養生宅",
    "信託或贈與": r"信託財產|贈與",
    "地上權": r"地上權",
}
# 這些備註很常見，不刪，只拿來解釋單價為什麼看起來偏高或偏低
HINTS = {
    "有增建或加蓋": r"增建|加蓋|外推|未登記建物|加窗",
    "有夾層": r"夾層",
    "有露台": r"露台|露臺",
    "含裝潢": r"裝潢",
    "含家具設備": r"傢俱|家具|設備費",
    "帶租約": r"租約",
}

# ---------------------------------------------------------------------------
# 讀懂官方欄位
# ---------------------------------------------------------------------------
_DIGIT = {c: i for i, c in enumerate("零一二三四五六七八九")}
_WIDE = str.maketrans("０１２３４５６７８９", "0123456789")


def cn_number(text: str) -> int | None:
    """把中文數字（例如「二十三」）換成 23。"""
    if not text or any(c not in _DIGIT and c not in "十百" for c in text):
        return None
    total, unit = 0, 0
    for c in text:
        if c == "百":
            total, unit = total + (unit or 1) * 100, 0
        elif c == "十":
            total, unit = total + (unit or 1) * 10, 0
        else:
            unit = _DIGIT[c]
    return total + unit


def floors_of(text: str) -> list[int]:
    """從「四層，陽台」這種寫法讀出賣的是哪幾樓；地下一層記成 -1。"""
    out = []
    for under, num in re.findall(r"(地下)?([零一二三四五六七八九十百]+)層", str(text)):
        n = cn_number(num)
        if n:
            out.append(-n if under else n)
    return sorted(set(out))


def roc_date(text) -> pd.Timestamp:
    """把民國日期（例如 1130512）換成西元日期，看不懂就留空。"""
    s = str(text).split(".")[0]
    if not s.isdigit() or not 6 <= len(s) <= 7:
        return pd.NaT
    y, m, d = int(s[:-4]) + 1911, int(s[-4:-2]), int(s[-2:])
    try:
        return pd.Timestamp(year=y, month=m or 1, day=d or 1)
    except ValueError:  # 例如 13 月、2 月 30 日
        return pd.NaT


def roc_dates(col: pd.Series) -> pd.Series:
    """整欄民國日期一次換完；相同的日期只算一次，比較快。"""
    known = {v: roc_date(v) for v in col.dropna().unique()}
    return pd.to_datetime(col.map(known))


def same_name(text: str) -> str:
    """把同一個地名的不同寫法統一：台→臺、形似的「巿」→市、官方檔裡壞掉的「峰」字修好。"""
    return str(text).replace("台", "臺").replace("巿", "市").replace("\x1bfa4b", "峰")


def _city_prefix(city: str) -> str:
    """門牌開頭可能出現的縣市名（含升格前的舊名），寫成比對規則。"""
    names = {"新北市": ["新北市", "臺北縣"]}.get(city, [city[:-1] + "市", city[:-1] + "縣"])
    return "|".join(n.replace("臺", "[臺台]").replace("市", "[市巿]") for n in names)


def split_address(address: str, district: str, city: str = "新北市") -> tuple[str, str]:
    """把門牌拆成「路名」和「棟別代號」；網頁只會用到路名，不留完整門牌。"""
    s = re.sub(r"\s", "", str(address)).translate(_WIDE)
    zone = district[:-1].replace("臺", "[臺台]")
    s = re.sub(rf"^({_city_prefix(city)})?({zone}[區市巿鎮鄉])?", "", s)
    s = re.sub(r"^[^路街道\d]{1,3}[里村](\d+鄰)?(?=\D{2,}(路|街|大道))", "", s)
    s = re.sub(r"(\d)段", lambda m: "零一二三四五六七八九"[int(m[1])] + "段", s)
    m = re.match(r"\D*?[^\d]+?(?:大道|路|街)(?:[一二三四五六七八九十]段)?", s)
    road = m[0] if m else re.match(r"\D*", s)[0]
    road = re.sub(r"巷.*弄$", "巷", road)  # 有些地方「某某巷幾弄」就是地名，只留到巷
    return road or "（沒有路名）", re.split(r"號", s)[0]


def note_tags(note, rules: dict[str, str]) -> str:
    """看備註符合哪幾類，回傳用頓號隔開的類別名稱。"""
    text = "" if pd.isna(note) else str(note)
    return "、".join(name for name, pat in rules.items() if re.search(pat, text))


# ---------------------------------------------------------------------------
# 清洗：每一步都記刪了幾筆、為什麼
# ---------------------------------------------------------------------------
RAW_COLUMNS = ("鄉鎮市區", "交易標的", "土地位置建物門牌", "土地移轉總面積平方公尺", "交易年月日", "交易筆棟數", "移轉層次",
               "總樓層數", "建物型態", "主要用途", "建築完成年月", "建物移轉總面積平方公尺", "總價元", "車位類別",
               "車位移轉總面積平方公尺", "車位總價元", "備註", "編號", "主建物面積")


def load_raw(city: str, folder: Path = RAW) -> pd.DataFrame:
    """把一個縣市每一季的買賣檔接在一起，只讀用得到的欄位，全部先當文字。"""
    parts = []
    for path in sorted(folder.glob(f"*/{CITIES[city]}_lvr_land_A.csv*")):
        part = pd.read_csv(path, dtype=str, encoding="utf-8-sig", usecols=lambda c: c.replace("(平方公尺)", "平方公尺") in RAW_COLUMNS)
        part.columns = [c.replace("(平方公尺)", "平方公尺") for c in part.columns]  # 有些季別的欄名多了括號
        parts.append(part)
    return pd.concat(parts, ignore_index=True).reindex(columns=list(RAW_COLUMNS))


class CleanLog:
    """清洗紀錄簿：記下每一步刪幾筆、剩幾筆、為什麼刪。"""

    def __init__(self, rows: int):
        """開一本新的紀錄簿，先寫下原始筆數。"""
        self.rows = [("0. 原始資料", 0, rows, "官方檔案全部接在一起")]

    def keep(self, df: pd.DataFrame, mask, step: str, why: str) -> pd.DataFrame:
        """只留下符合條件的資料，並把刪掉的筆數寫進紀錄簿。"""
        out = df[np.asarray(mask, dtype=bool)]
        self.rows.append((step, len(df) - len(out), len(out), why))
        return out.copy()

    def table(self) -> pd.DataFrame:
        """把紀錄簿轉成表格。"""
        return pd.DataFrame(self.rows, columns=["步驟", "刪掉幾筆", "剩下幾筆", "為什麼"])


def clean(raw: pd.DataFrame, city: str = "新北市", start: pd.Timestamp = TREND_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """把官方原始資料洗成可以比價的乾淨表格，回傳（資料, 清洗紀錄）。"""
    log = CleanLog(len(raw))
    df = log.keep(raw, ~raw["鄉鎮市區"].str.contains("The villages", na=False),
                  "1. 英文標題列", "每個官方檔第二列是英文欄名，不是成交")
    if df["鄉鎮市區"].isna().any():
        df = log.keep(df, df["鄉鎮市區"].notna(), "1b. 沒寫行政區", "官方檔沒有寫在哪一區，沒辦法比")
    df = log.keep(df, df["交易標的"].isin(["房地(土地+建物)", "房地(土地+建物)+車位"]),
                  "2. 不是買房子", "只賣土地、只賣車位、只賣建物，不能和整間房子比")
    df["交易日"] = roc_dates(df["交易年月日"])
    df = log.keep(df, df["交易日"] >= start,
                  "3. 交易日太早", f"官方檔照登記日分季，混有很多早年簽約的案子；只留 {start:%Y-%m-%d} 之後成交")
    df = log.keep(df, ~df["編號"].duplicated(keep="last"), "4a. 編號重複", "同一筆在不同期的檔案重複出現，留最新一筆")
    same = ["鄉鎮市區", "土地位置建物門牌", "交易年月日", "總價元", "建物移轉總面積平方公尺", "移轉層次"]
    df = log.keep(df, ~df.duplicated(same, keep="last"), "4b. 內容重複", "門牌、日期、總價、面積、樓層都一樣，編號不同，視為同一筆")

    df["類型"] = df["建物型態"].str.split("(").str[0].map(TYPE_OF)
    df = log.keep(df, df["類型"].notna(), "5. 不是大樓、公寓、透天", "官方標成廠辦、店面等其他型態")
    df = log.keep(df, df["主要用途"].isin(HOME_USES), "6. 不是住宅用途", "商業、辦公、工業等用途的行情和住宅不同")
    houses = pd.to_numeric(df["交易筆棟數"].str.extract(r"建物(\d+)")[0], errors="coerce")
    df = log.keep(df, houses == 1, "7. 一次賣好幾戶", "總價混在一起，算不出單戶單價")

    df["完工日"] = roc_dates(df["建築完成年月"])
    df = log.keep(df, ~(df["完工日"] > df["交易日"]), "8. 簽約時還沒蓋好", "是預售價，簽約到交屋可能差好幾年，不和成屋比")
    df = log.keep(df, df["完工日"].notna(), "9. 沒有完工日期", "算不出屋齡（多半是很老的公寓或透天）")

    num = {c: pd.to_numeric(df[c], errors="coerce") for c in
           ["總價元", "建物移轉總面積平方公尺", "土地移轉總面積平方公尺", "車位移轉總面積平方公尺", "車位總價元", "主建物面積"]}
    has_park = df["交易標的"].str.contains("車位") | df["車位類別"].notna()
    df["有車位"] = has_park
    df["車位價"] = num["車位總價元"].fillna(0) / 1e4
    df["車位坪"] = num["車位移轉總面積平方公尺"].fillna(0) / SQM_PER_PING
    df["總價"] = num["總價元"] / 1e4
    df["坪數"] = num["建物移轉總面積平方公尺"] / SQM_PER_PING - df["車位坪"]
    df["土地坪"] = num["土地移轉總面積平方公尺"].fillna(0) / SQM_PER_PING
    df["主建物坪"] = num["主建物面積"].fillna(0) / SQM_PER_PING
    df = log.keep(df, ~df["有車位"] | ((df["車位價"] > 0) & (df["車位坪"] > 0)),
                  "10. 車位沒拆開", "有車位，但官方沒寫車位的價格或面積，扣不掉就算不出房子單價")
    df["房價"] = df["總價"] - df["車位價"]
    df = log.keep(df, (df["房價"] > 0) & (df["坪數"] > 0), "11. 扣掉車位後不合理", "扣掉車位後，價格或坪數變成 0 或負數")
    df = log.keep(df, df["坪數"] >= MIN_PING, f"11b. 不到 {MIN_PING} 坪", "多半只買到房子的一部分持分，不是整戶")

    floors = df["移轉層次"].map(floors_of)
    df["樓層"] = floors.map(lambda f: f[0] if f else 0)
    df["總樓層"] = df["總樓層數"].map(lambda t: (floors_of(t) or [0])[0])
    is_house = df["類型"] == "透天"
    ok = is_house | ((floors.map(len) == 1) & (df["樓層"] >= 1) & (df["樓層"] <= df["總樓層"]))
    df = log.keep(df, ok & (df["總樓層"] >= 1), "12. 樓層不能比", "跨好幾層一起賣、只賣地下室，或樓層看不懂")
    df.loc[df["類型"] == "透天", "樓層"] = 0

    df["單價"] = df["房價"] / df["坪數"]
    df["屋齡"] = ((df["交易日"] - df["完工日"]).dt.days / 365.25).clip(lower=0)
    df["特殊備註"] = [note_tags(n, SPECIAL) for n in df["備註"]]
    df["特殊關係"] = df["備註"].str.contains(RELATION, na=False)
    df["提示"] = [note_tags(n, HINTS) for n in df["備註"]]
    log.rows.append(("（沒有刪）單價特別高或低", 0, len(df), "這正是要找的怪價，不能先刪掉"))
    odd = (df["特殊備註"] != "") & ~df["特殊關係"]
    df = log.keep(df, ~odd, "13. 特殊交易備註",
                  "備註寫明債務抵償、急賣、瑕疵、合建都更、毛胚、只賣持分等，價格本來就不能跟一般成交比")
    log.rows.append(("14. 特殊關係交易另外放", int(df["特殊關係"].sum()), int((~df["特殊關係"]).sum()),
                     "官方備註寫明親友、員工、共有人等關係；模型看不到，只拿來驗證"))

    df["鄉鎮市區"] = df["鄉鎮市區"].map(same_name)
    parts = [split_address(a, d, city) for a, d in zip(df["土地位置建物門牌"], df["鄉鎮市區"])]
    df["路段"] = [p[0] for p in parts]
    df["棟別"] = pd.factorize(np.array([f"{d}{p[1]}" for d, p in zip(df["鄉鎮市區"], parts)], dtype=object))[0]
    df = df.rename(columns={"鄉鎮市區": "行政區"}).sort_values(["交易日", "編號"], kind="stable")
    cols = ["行政區", "類型", "路段", "棟別", "交易日", "屋齡", "坪數", "主建物坪", "土地坪", "樓層", "總樓層",
            "總價", "有車位", "車位價", "車位坪", "房價", "單價", "提示", "特殊關係"]
    out = df[cols].reset_index(drop=True)
    out.insert(0, "代號", np.arange(1, len(out) + 1))  # 自己編的流水號，不是官方編號
    return out, log.table()


# ---------------------------------------------------------------------------
# 走勢：每一季的單價中位數和成交筆數
# ---------------------------------------------------------------------------
def quarter_name(day) -> str:
    """把日期寫成「2026 第 3 季」。"""
    day = pd.Timestamp(day)
    return f"{day.year} 第 {day.quarter} 季"


def trend(trades: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """算每個行政區、每種類型、每一季的單價中位數和筆數；筆數太少就不給中位數，最近的季標還沒登記完。"""
    quarters = pd.date_range(TREND_START, data_end, freq="QS")
    df = trades.assign(季=trades["交易日"].dt.to_period("Q").dt.start_time)
    both = pd.concat([df, df.assign(行政區=WHOLE)])
    got = both.groupby(["行政區", "類型", "季"])["單價"].agg(中位數="median", 筆數="size")
    pairs = both[["行政區", "類型"]].drop_duplicates()
    index = pd.MultiIndex.from_tuples([(z, t, q) for z, t in pairs.itertuples(index=False) for q in quarters],
                                      names=["行政區", "類型", "季"])
    out = got.reindex(index).reset_index()
    out["筆數"] = out["筆數"].fillna(0).astype(int)
    out["中位數"] = out["中位數"].where(out["筆數"] >= QUARTER_MIN)
    last_day = out["季"] + pd.offsets.QuarterEnd(0)
    out["未登記完"] = last_day > data_end - pd.DateOffset(months=UNSETTLED_MONTHS)
    return out.sort_values(["行政區", "類型", "季"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 估價模型：比較法（先調整條件差異，再看最像的成交）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """「多像才算像」的設定：數字越小，那個條件差一點就越不像。由 build.py tune 只用舊資料挑出來。"""
    age: float = 6.0  # 屋齡差幾年
    area: float = 0.25  # 坪數差幾成（取對數）
    floor: float = 6.0  # 樓層差幾層
    total: float = 5.0  # 總樓層差幾層
    months: float = 9.0  # 成交時間差幾個月
    first: float = 1.5  # 一個是一樓、一個不是，扣幾分
    road: float = 1.5  # 不同路段扣幾分；0 = 不看路段
    building: float = 0.5  # 不同棟扣幾分；0 = 不看
    land: float = 0.4  # 透天的土地／建物比例差幾成（取對數）
    k: int = 40  # 最多看幾筆相似成交
    prior: float = 0.5  # 相似成交不夠時，往整體行情靠攏的力道

    def without_road(self) -> "Settings":
        """關掉路段和同棟，只看使用者指定的條件：同區、同類型、屋齡、坪數、樓層、時間。"""
        return replace(self, road=0.0, building=0.0)


RANGE = (0.05, 0.95)  # 合理範圍：一般成交裡中間九成會落在這裡
ODD = (0.01, 0.99)  # 怪價：比 99% 的一般成交更低或更高的那一端
MIN_GAP = 0.20  # 而且至少要離估價 20%，避免範圍很窄時抓到小差距
TOP_N = 5  # 附幾筆最像的成交
POOL_N = 40  # 輸入一間房子時，拿最像的幾筆來數「有幾筆比它低」
MIN_ZONE = 30  # 同區同類型的成交少於這個筆數，就不估、也不標怪價
FEW_COMPS = 3.0  # 相似成交的「等效筆數」低於這個，估價本身就不穩


def _hinge(x: np.ndarray, knots) -> list[np.ndarray]:
    """把一個條件拆成幾段折線，讓「屋齡 0–5 年」和「30 年以上」可以有不同的跌價速度。"""
    return [x] + [np.maximum(x - k, 0) for k in knots]


def _month(dates, start: pd.Timestamp) -> np.ndarray:
    """把日期換成從起算日開始的第幾個月。"""
    return ((pd.to_datetime(dates) - start).dt.days / 30.4375).to_numpy(float)


def _land_ratio(df: pd.DataFrame) -> np.ndarray:
    """算每坪建物配到幾坪土地（取對數），透天的價值主要看土地。"""
    ratio = df["土地坪"].to_numpy(float) / df["坪數"].to_numpy(float)
    return np.log(np.clip(ratio, 0.05, 20))


def _groups(df: pd.DataFrame, start: pd.Timestamp, last_month: float) -> dict[str, np.ndarray]:
    """把每個條件變成一組可以加總的數字欄位（行政區另外處理）。"""
    age, ping = df["屋齡"].to_numpy(float), np.log(df["坪數"].to_numpy(float))
    floor, total = df["樓層"].to_numpy(float), df["總樓層"].to_numpy(float)
    month = np.minimum(_month(df["交易日"], start), last_month)  # 超過舊資料的時間，用最後一個月的行情
    house = (df["類型"] == "透天").to_numpy()
    out = {
        "屋齡": _hinge(age / 10, (0.5, 1.5, 3.0, 4.5)),
        "坪數": _hinge(ping, np.log((15, 25, 40, 60))),
        "樓層": [(floor == 1) * 1.0, ((floor == total) & (floor > 1)) * 1.0, np.where(house, 0, floor / total),
                 *_hinge(total / 10, (1.0, 2.0))],
        "成交時間": _hinge(month / 12, np.arange(0.5, last_month / 12 - 0.25, 0.5)),
        "土地比例": _hinge(np.where(house, _land_ratio(df), 0), (0.0,)),
    }
    return {k: np.column_stack(v) for k, v in out.items()}


@dataclass
class TypeModel:
    """一種房屋類型的模型：各條件的調整係數，加上所有可以拿來對照的舊成交。"""
    districts: list[str]
    slices: dict[str, slice]
    coef: np.ndarray
    center: np.ndarray
    start: pd.Timestamp
    last_month: float
    comps: pd.DataFrame
    resid: np.ndarray
    scale: float


@dataclass
class Model:
    """完整模型：三種類型各一個，加上合理範圍的上下界。"""
    settings: dict[str, Settings]
    types: dict[str, TypeModel]
    bounds: dict[str, dict[float, float]] = field(default_factory=dict)
    stretch: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)  # 哪些區、哪種情況要放寬範圍
    medians: dict = field(default_factory=dict)


def _design(df: pd.DataFrame, districts: list[str], start: pd.Timestamp, last_month: float) -> tuple[np.ndarray, dict[str, slice]]:
    """排出計算用的大表，並記住每個條件佔哪幾欄。"""
    code = pd.Categorical(df["行政區"], categories=districts).codes
    zone = np.zeros((len(df), len(districts)))
    zone[np.arange(len(df))[code >= 0], code[code >= 0]] = 1.0
    blocks, slices, at = [zone], {"行政區": slice(0, len(districts))}, len(districts)
    for name, block in _groups(df, start, last_month).items():
        blocks.append(block)
        slices[name] = slice(at, at + block.shape[1])
        at += block.shape[1]
    return np.column_stack(blocks), slices


def fit(trades: pd.DataFrame, settings: dict[str, Settings] | None = None, start: pd.Timestamp | None = None) -> Model:
    """用一批成交學出每個條件值多少錢；太離譜的成交會自動降低影響力。"""
    start = pd.Timestamp(start) if start is not None else trades["交易日"].min().replace(day=1)
    settings = {t: (settings or {}).get(t, Settings()) for t in TYPES}
    types = {}
    for name in TYPES:
        part = trades[trades["類型"] == name].reset_index(drop=True)
        if len(part) < 100:
            continue
        districts, last = sorted(part["行政區"].unique()), float(_month(part["交易日"], start).max())
        x, slices = _design(part, districts, start, last)
        y = np.log(part["單價"].to_numpy(float))
        center = x.mean(axis=0)
        center[: len(districts)] = 0.0
        xc, w = x - center, np.ones(len(y))
        for _ in range(8):  # 反覆估計：離譜的成交權重越來越小
            gram = (xc * w[:, None]).T @ xc + np.eye(x.shape[1]) * 2.0
            coef = np.linalg.solve(gram, (xc * w[:, None]).T @ (y - y.mean()))
            res = y - y.mean() - xc @ coef
            scale = 1.4826 * np.median(np.abs(res - np.median(res)))
            w = 1.0 / np.maximum(1.0, np.abs(res) / (1.5 * scale))
        coef = coef.copy()
        coef[: len(districts)] += y.mean()  # 把平均價併進行政區，後面比較好算
        types[name] = TypeModel(districts, slices, coef, center, start, last, part, res, float(scale))
    med = {(d, t): float(np.log(g).median()) for (d, t), g in trades.groupby(["行政區", "類型"])["單價"]}
    return Model(settings, types, medians=med)


def _base(tm: TypeModel, df: pd.DataFrame) -> np.ndarray:
    """只看條件（還沒看相似成交）的估價，取對數。"""
    x, _ = _design(df, tm.districts, tm.start, tm.last_month)
    unknown = ~df["行政區"].isin(tm.districts).to_numpy()  # 沒看過的行政區，用各區平均當起點
    return (x - tm.center) @ tm.coef + unknown * tm.coef[: len(tm.districts)].mean()


def _distance(tm: TypeModel, target: pd.DataFrame, comps: pd.DataFrame, st: Settings) -> np.ndarray:
    """算每筆目標和每筆成交「有多不像」，數字越小越像。"""
    def gap(a, b, scale):
        """兩邊的差距除以容許差距，再平方。"""
        return ((a[:, None].astype(np.float32) - b[None, :].astype(np.float32)) / np.float32(scale)) ** 2

    def col(df, name):
        """取出一欄變成數字陣列。"""
        return df[name].to_numpy()

    d = gap(col(target, "屋齡"), col(comps, "屋齡"), st.age)
    d += gap(np.log(col(target, "坪數")), np.log(col(comps, "坪數")), st.area)
    d += gap(_month(target["交易日"], tm.start), _month(comps["交易日"], tm.start), st.months)
    d += gap(col(target, "總樓層"), col(comps, "總樓層"), st.total)
    if (target["類型"].iloc[0]) == "透天":
        d += gap(_land_ratio(target), _land_ratio(comps), st.land)
    else:
        d += gap(col(target, "樓層"), col(comps, "樓層"), st.floor)
        d += np.float32(st.first) * ((col(target, "樓層") == 1)[:, None] != (col(comps, "樓層") == 1)[None, :])
    if st.road:
        a, b = pd.factorize(pd.concat([target["路段"], comps["路段"]]))[0], len(target)
        d += np.float32(st.road) * (a[:b, None] != a[None, b:])
    if st.building:
        d += np.float32(st.building) * (col(target, "棟別")[:, None] != col(comps, "棟別")[None, :])
    return d


def predict(model: Model, targets: pd.DataFrame, chunk: int = 400) -> pd.DataFrame:
    """估每筆的合理單價和不確定程度；目標本身如果也在成交資料裡，會自動排除自己。"""
    out = pd.DataFrame(index=targets.index, columns=["log估價", "誤差尺度", "等效筆數", "相似總分"], dtype=float)
    for (district, kind), group in targets.groupby(["行政區", "類型"], sort=False):
        tm, st = model.types[kind], model.settings[kind]
        pick = (tm.comps["行政區"] == district).to_numpy()
        comps, resid = tm.comps[pick], tm.resid[pick]
        base, ids = _base(tm, group), comps["代號"].to_numpy()
        for i in range(0, len(group), chunk):
            part = group.iloc[i:i + chunk]
            if not len(comps):
                out.loc[part.index] = np.column_stack([base[i:i + chunk], np.full(len(part), tm.scale * 1.5),
                                                       np.zeros(len(part)), np.zeros(len(part))])
                continue
            d = _distance(tm, part, comps, st)
            d[part["代號"].to_numpy()[:, None] == ids[None, :]] = np.inf
            k = min(st.k, len(comps))
            near = np.argpartition(d, k - 1, axis=1)[:, :k]
            w = np.exp(-0.5 * np.take_along_axis(d, near, axis=1).astype(np.float64))
            r = resid[near]
            mid = _weighted_median(r, w)
            clipped = np.clip(r, mid[:, None] - 2 * tm.scale, mid[:, None] + 2 * tm.scale)
            total = w.sum(axis=1)
            local = (w * clipped).sum(axis=1) / (total + st.prior)
            var = ((w * (clipped - local[:, None]) ** 2).sum(axis=1) + tm.scale ** 2) / (total + 1)
            n_eff = total ** 2 / np.maximum((w ** 2).sum(axis=1), 1e-12) * np.minimum(total, 1)
            out.loc[part.index] = np.column_stack([base[i:i + chunk] + local, np.sqrt(var), n_eff, total])
    return out


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """每一列各自算加權中位數，比平均不怕極端值。"""
    order = np.argsort(values, axis=1)
    v, w = np.take_along_axis(values, order, 1), np.take_along_axis(weights, order, 1)
    cum = np.cumsum(w, axis=1)
    pos = (cum >= cum[:, -1:] / 2).argmax(axis=1)
    return v[np.arange(len(v)), pos]


EVIDENCE = (0.2, 1.0, 3.0)  # 「相似總分」分成四級：幾乎沒有、很少、一些、很多


def _level(pred: pd.DataFrame) -> np.ndarray:
    """看相似成交夠不夠多，分成 0 到 3 級。"""
    return np.searchsorted(EVIDENCE, pred["相似總分"].to_numpy(float)).astype(str)


def _spread(z: np.ndarray, keys: np.ndarray, prior: int = 100) -> dict[str, float]:
    """算每一組實際偏離的寬度是整體的幾倍；筆數少的組往 1 倍靠攏。"""
    def width(v):
        """中間九成有多寬。"""
        return float(np.quantile(v, 0.95) - np.quantile(v, 0.05))

    every = width(z)
    return {k: (len(v) * width(v) / every + prior) / (len(v) + prior) for k, v in pd.Series(z).groupby(keys)}


def _width(model: Model, trades: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    """每筆的誤差尺度，乘上該區和該級的放寬比例。"""
    s, level = pred["誤差尺度"].to_numpy(float).copy(), _level(pred)
    for i, (kind, zone) in enumerate(zip(trades["類型"], trades["行政區"])):
        table = model.stretch.get(kind, {})
        s[i] *= table.get("相似", {}).get(level[i], 1.0) * table.get("行政區", {}).get(zone, 1.0)
    return s


def calibrate(model: Model, trades: pd.DataFrame, pred: pd.DataFrame) -> Model:
    """看一般成交實際偏離多少，定出放寬比例、合理範圍和怪價的界線（每種類型各一組）。"""
    grid = [round(i / 100, 2) for i in range(1, 100)]
    gap, level = (np.log(trades["單價"]) - pred["log估價"]).to_numpy(float), _level(pred)
    bounds, stretch = {}, {}
    for kind in TYPES:
        m = (trades["類型"] == kind).to_numpy()
        if not m.any():
            continue
        z, zone = gap[m] / pred["誤差尺度"].to_numpy(float)[m], trades["行政區"].to_numpy()[m]
        by_level = _spread(z, level[m])
        z = z / np.array([by_level[k] for k in level[m]])
        by_zone = _spread(z, zone)
        z = z / np.array([by_zone[k] for k in zone])
        stretch[kind] = {"相似": by_level, "行政區": by_zone}
        bounds[kind] = dict(zip(grid, np.quantile(z, grid).astype(float).tolist()))
    return replace(model, bounds=bounds, stretch=stretch)


def with_bounds(model: Model, saved: dict) -> Model:
    """把存在檔案裡的範圍界線和放寬比例套回模型。"""
    bounds = {t: {float(q): v for q, v in b.items()} for t, b in saved["界線"].items()}
    return replace(model, bounds=bounds, stretch=saved["放寬"])


def ruler(model: Model) -> dict:
    """把範圍界線和放寬比例整理成可以存檔的樣子。"""
    return {"界線": model.bounds, "放寬": model.stretch}


def score(model: Model, trades: pd.DataFrame, pred: pd.DataFrame | None = None) -> pd.DataFrame:
    """把每筆成交和合理範圍比，標出偏低、偏高和是不是怪價。"""
    pred = predict(model, trades) if pred is None else pred
    out = trades.copy()
    est, s = pred["log估價"], pd.Series(_width(model, trades, pred), index=trades.index)

    def edge(q):
        """某一條界線換回萬元／坪。"""
        return np.exp(est + s * trades["類型"].map(lambda t: model.bounds[t][q]).astype(float))

    out["估價"], out["等效筆數"] = np.exp(est), pred["等效筆數"]
    out["下限"], out["上限"] = edge(RANGE[0]), edge(RANGE[1])
    out["偏離"] = out["單價"] / out["估價"] - 1
    out["強度"] = (np.log(out["單價"]) - est) / s
    low = (out["單價"] < edge(ODD[0])) & (out["偏離"] <= -MIN_GAP)
    high = (out["單價"] > edge(ODD[1])) & (out["偏離"] >= MIN_GAP)
    enough = enough_deals(model, trades)
    out["怪價"] = np.select([low & enough, high & enough], ["偏低", "偏高"], "")
    return out


def enough_deals(model: Model, trades: pd.DataFrame) -> np.ndarray:
    """看每筆所在的區和類型有沒有至少 30 筆成交可對照；不夠就不下判斷。"""
    size = pd.concat([tm.comps for tm in model.types.values()]).groupby(["行政區", "類型"]).size()
    return np.array([size.get(key, 0) >= MIN_ZONE for key in zip(trades["行政區"], trades["類型"])])


# ---------------------------------------------------------------------------
# 準不準：和「直接用該區中位數」比
# ---------------------------------------------------------------------------
def median_baseline(old: pd.DataFrame, new: pd.DataFrame, months: int | None = None) -> np.ndarray:
    """最簡單的對手：直接拿該區、該類型舊成交的單價中位數當估價。"""
    if months:
        old = old[old["交易日"] >= old["交易日"].max() - pd.DateOffset(months=months)]
    by_zone, by_type = old.groupby(["行政區", "類型"])["單價"].median(), old.groupby("類型")["單價"].median()
    return np.array([by_zone.get((d, t), by_type.get(t)) for d, t in zip(new["行政區"], new["類型"])], float)


MIN_TEST = 100  # 測試筆數不到這個數，就當作「資料太少，無法確認」
HIT_FLOOR, HIT_LOW, HIT_HIGH = 0.80, 0.85, 0.95  # 合理範圍設計成罩住 90%：低於 80% 不開放；不在 85%–95% 要提醒


def judge(result: dict) -> dict:
    """照「過關標準」看某縣市某類型能不能給估價，並用白話寫出原因。"""
    if result["筆數"] < MIN_TEST or "採用版" not in result:
        return {"開放": False, "程度": "資料太少", "原因": f"可以拿來測試的成交只有 {result['筆數']} 筆，太少，無法確認準不準"}
    ours, hit = result["採用版"]["模型誤差"], result["合理範圍命中率"]
    if result["採用版"]["差距下限"] <= 0:
        return {"開放": False, "程度": "沒有比較準", "原因": "測試時沒有比直接用該區中位數準"}
    if result["對近12月中位數"]["差距下限"] <= 0:
        return {"開放": False, "程度": "沒有比較準", "原因": "測試時沒有比最近一年的該區中位數準"}
    if hit < HIT_FLOOR:
        return {"開放": False, "程度": "範圍罩不住", "原因": f"合理範圍應該罩住 90%，測試時只罩住 {hit:.0%}"}
    level = "準" if ours <= 0.10 else "可以參考" if ours <= 0.15 else "只能當線索"
    note = f"合理範圍偏窄，測試時只罩住 {hit:.0%}（目標 90%）" if hit < HIT_LOW else (
        f"合理範圍偏寬，測試時罩住 {hit:.0%}（目標 90%）" if hit > HIT_HIGH else "")
    return {"開放": True, "程度": level, "原因": note}


def window_start(cut: pd.Timestamp, years: int) -> pd.Timestamp:
    """算切點往前幾年是哪一天；0 代表從 2016 年開始。"""
    return TREND_START if not years else cut - pd.DateOffset(years=years)


def pct_error(actual, guess) -> np.ndarray:
    """估價和實際單價差幾成（不分高低）。"""
    return np.abs(np.asarray(guess, float) / np.asarray(actual, float) - 1)


def compare_error(ours: np.ndarray, rival: np.ndarray, seed: int = 20261224, rounds: int = 1000) -> dict[str, float]:
    """比兩種估法的誤差中位數，並用重抽樣算差距的 95% 信賴區間（正數 = 我們比較準）。"""
    rng = np.random.default_rng(seed)
    diff = np.empty(rounds)
    for i in range(rounds):
        pick = rng.integers(0, len(ours), len(ours))
        diff[i] = np.median(rival[pick]) - np.median(ours[pick])
    low, high = np.quantile(diff, [0.025, 0.975])
    return {"模型誤差": float(np.median(ours)), "中位數誤差": float(np.median(rival)),
            "差距下限": float(low), "差距上限": float(high),
            "模型10%內": float((ours <= 0.10).mean()), "中位數10%內": float((rival <= 0.10).mean())}


# ---------------------------------------------------------------------------
# 說明：最像的成交、條件拆解、可能是哪個條件造成的
# ---------------------------------------------------------------------------
def similar(model: Model, target: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """找出和這一筆最像的 n 筆成交，並把它們的單價換算成「如果條件和這間一樣」。"""
    kind, district = target["類型"].iloc[0], target["行政區"].iloc[0]
    tm = model.types[kind]
    pick = ((tm.comps["行政區"] == district) & (tm.comps["代號"] != target["代號"].iloc[0])).to_numpy()
    comps, resid = tm.comps[pick].copy(), tm.resid[pick]
    if comps.empty:
        return comps.assign(不像程度=0.0, 換算單價=0.0)
    comps["不像程度"] = _distance(tm, target, comps, model.settings[kind])[0]
    comps["換算單價"] = np.exp(_base(tm, target)[0] + resid)
    return comps.nsmallest(n, "不像程度").reset_index(drop=True)


def breakdown(model: Model, target: pd.DataFrame) -> pd.DataFrame:
    """把估價拆開：從該區普通條件的行情出發，每個條件各加或減了幾 %。"""
    tm = model.types[target["類型"].iloc[0]]
    x, slices = _design(target, tm.districts, tm.start, tm.last_month)
    effect = (x - tm.center)[0] * tm.coef
    base = _base(tm, target)[0]
    rows = [("行政區基準單價", float(np.exp(base - effect[len(tm.districts):].sum())), None)]
    price = rows[0][1]
    for name, part in list(slices.items())[1:]:
        if name == "土地比例" and target["類型"].iloc[0] != "透天":
            continue
        price *= float(np.exp(effect[part].sum()))
        rows.append((name, price, float(np.exp(effect[part].sum()) - 1)))
    est = float(np.exp(predict(model, target)["log估價"].iloc[0]))
    rows.append(("路段與鄰近相似成交", est, est / price - 1))
    return pd.DataFrame(rows, columns=["條件", "調整後單價", "影響"])


@dataclass(frozen=True)
class Reference:
    """各區各類型的「平常值」：車位一般多少錢、哪些坪數和屋齡算少見。"""
    parking: dict
    parking_all: float
    usual: dict

    @classmethod
    def build(cls, trades: pd.DataFrame) -> "Reference":
        """從一般成交算出平常值。"""
        park = trades[trades["有車位"]]
        by_zone = park.groupby("行政區")["車位價"].agg(["median", "size"])
        usual = {key: {c: (float(g[c].quantile(0.02)), float(g[c].quantile(0.98))) for c in ("坪數", "屋齡")}
                 for key, g in trades.groupby(["行政區", "類型"])}
        return cls(by_zone.loc[by_zone["size"] >= 30, "median"].to_dict(), float(park["車位價"].median()), usual)


def reasons(row: pd.Series, near: pd.DataFrame, ref: Reference) -> list[tuple[str, str]]:
    """逐一檢查每個條件：換成平常值後，單價會不會回到合理範圍；會的話就是它造成的。"""
    low, high, up = row["下限"], row["上限"], row["怪價"] == "偏高"
    found = []

    def inside(price):
        """看換算後的單價有沒有回到合理範圍。"""
        return low <= price <= high

    if row["有車位"]:
        usual = ref.parking.get(row["行政區"], ref.parking_all)
        alt = (row["總價"] - usual) / row["坪數"]
        if inside(alt):
            found.append(("車位價格", f"登記車位價格為 {row['車位價']:,.0f} 萬元，本區一般約 {usual:,.0f} 萬元。"
                                  f"以一般價格換算，單價為每坪 {alt:.1f} 萬元，落在參考價格區間內"))
    ratio = near["主建物坪"] / near["坪數"]
    usual_ratio = float(ratio[ratio > 0].median()) if (ratio > 0).any() else 0
    if usual_ratio and row["主建物坪"] > 0:
        alt = row["房價"] / (row["主建物坪"] / usual_ratio)
        if inside(alt):
            found.append(("登記坪數", f"主建物占登記坪數 {row['主建物坪'] / row['坪數']:.0%}，相似成交約 {usual_ratio:.0%}。"
                                  f"以一般比例換算，單價為每坪 {alt:.1f} 萬元，落在參考價格區間內"))
    tags = [t for t in str(row["提示"]).split("、") if t]
    extra = [t for t in tags if t != "帶租約"]
    if up and extra:
        found.append(("官方備註", f"備註載明{'、'.join(extra)}。此類項目多未計入登記坪數或另行計價，單價可能偏高"))
    if not up and "帶租約" in tags:
        found.append(("官方備註", "備註載明帶租約，成交價格可能較低"))
    if up and row["類型"] != "透天" and row["樓層"] == 1:
        found.append(("樓層", "位於一樓。是否臨路、能否作為店面對價格影響較大，資料未載明"))
    if row["類型"] == "透天" and len(near):
        mine, usual = row["土地坪"] / row["坪數"], float((near["土地坪"] / near["坪數"]).median())
        if (up and mine > usual * 1.5) or (not up and mine < usual / 1.5):
            found.append(("土地坪數", f"每坪建物對應土地 {mine:.1f} 坪，相似成交約 {usual:.1f} 坪。透天的價格主要受土地影響"))
    for col, unit in (("坪數", "坪"), ("屋齡", "年")):
        a, b = ref.usual.get((row["行政區"], row["類型"]), {}).get(col, (-np.inf, np.inf))
        if not a <= row[col] <= b:
            found.append((col, f"{col} {row[col]:.0f} {unit}在本區較少見，可對照的成交有限，估計結果較不穩定"))
    if len(near) and near["單價"].min() * 0.97 <= row["單價"] <= near["單價"].max() * 1.03:
        found.append(("鄰近行情", "最相似的 5 筆成交中，亦有相近的單價，可能與社區或路段行情有關"))
    if row["等效筆數"] < FEW_COMPS:
        found.append(("相似成交太少", "條件相近的成交不足，估計結果較不穩定"))
    return found


NO_REASON = ("條件解釋不了", "車位、坪數、樓層、屋齡與備註均無法解釋價差")


def explain_odd(model: Model, scored: pd.DataFrame, ref: Reference) -> pd.DataFrame:
    """替每一筆怪價寫上原因，並排出先查哪些：條件解釋不了的排最前面。"""
    out = scored.copy()
    out["原因"], out["原因說明"], out["查證順序"] = "", "", ""
    for i in out.index[out["怪價"] != ""]:
        near = similar(model, out.loc[[i]])
        found = reasons(out.loc[i], near, ref)
        out.at[i, "查證順序"] = "再查" if found else "先查"
        found = found or [NO_REASON]
        out.at[i, "原因"] = "、".join(dict.fromkeys(f[0] for f in found))
        out.at[i, "原因說明"] = "；".join(f[1] for f in found)
    return out


# ---------------------------------------------------------------------------
# 驗證：假的怪價
# ---------------------------------------------------------------------------
FAKES = {  # 名稱：（房價乘幾倍, 坪數乘幾倍）
    "總價少五成": (0.5, 1.0),
    "總價少三成": (0.7, 1.0),
    "總價多三成": (1.3, 1.0),
    "總價多六成": (1.6, 1.0),
    "坪數單位寫錯（平方公尺當成坪）": (1.0, SQM_PER_PING),
}


def make_fakes(trades: pd.DataFrame, each: int = 20, seed: int = 20261224) -> tuple[pd.DataFrame, pd.DataFrame]:
    """從一般成交隨機抽兩批：一批改成假怪價，一批原封不動當對照。"""
    total = each * len(FAKES)
    pick = trades.sample(total * 2, random_state=seed)
    fake, control = pick.iloc[:total].copy(), pick.iloc[total:].copy()
    fake["假怪價"] = np.repeat(list(FAKES), each)
    times = np.array([FAKES[k] for k in fake["假怪價"]])
    fake["房價"] *= times[:, 0]
    for col in ("坪數", "主建物坪"):
        fake[col] *= times[:, 1]
    fake["總價"] = fake["房價"] + fake["車位價"]
    fake["單價"] = fake["房價"] / fake["坪數"]
    return fake, control


def auc(odd: np.ndarray, normal: np.ndarray) -> float:
    """隨機各抽一筆，怪的那筆分數比較高的機率；0.5 = 跟丟銅板一樣。"""
    both = pd.Series(np.concatenate([odd, normal])).rank()
    return float((both[: len(odd)].sum() - len(odd) * (len(odd) + 1) / 2) / (len(odd) * len(normal)))


# ---------------------------------------------------------------------------
# 輸入一間房子，看開價在哪裡
# ---------------------------------------------------------------------------


def quote(model: Model, house: dict) -> dict:
    """估一間房子的合理單價範圍，並算出開價落在範圍的哪裡。"""
    kind, district = house["類型"], house["行政區"]
    comps = model.types[kind].comps
    count = int((comps["行政區"] == district).sum())
    if count < MIN_ZONE:
        return {"可以估": False, "原因": f"{district}的{kind}近 3 年可比成交只有 {count} 筆，太少，不估"}
    day = pd.Timestamp(house.get("日期") or comps["交易日"].max())
    row = pd.DataFrame([{
        "代號": -1, "棟別": -1, "行政區": district, "類型": kind, "路段": house.get("路段") or "", "交易日": day,
        "屋齡": float(house["屋齡"]), "坪數": float(house["坪數"]), "土地坪": float(house.get("土地坪") or 0),
        "樓層": 0 if kind == "透天" else int(house["樓層"]), "總樓層": int(house["總樓層"])}])
    guess = predict(model, row)
    pred, s, cut = guess.iloc[0], float(_width(model, row, guess)[0]), model.bounds[kind]
    est = pred["log估價"]
    unit = (float(house["開價"]) - float(house.get("車位價") or 0)) / float(house["坪數"])
    if unit <= 0:
        return {"可以估": False, "原因": "開價扣除車位價格後為零或負數，請確認填寫內容"}
    z = (np.log(unit) - est) / s
    near = similar(model, row, POOL_N)
    low, high = np.exp(est + s * cut[RANGE[0]]), np.exp(est + s * cut[RANGE[1]])
    if unit < low:
        where = "低於合理範圍，值得查"
    elif unit > high:
        where = "高於合理範圍，值得查"
    else:
        where = "在合理範圍內，" + ("偏低" if z < cut[0.25] else "偏高" if z > cut[0.75] else "接近中間")
    return {"可以估": True, "單價": unit, "估價": float(np.exp(est)), "下限": float(low), "上限": float(high),
            "位置": where, "比了幾筆": len(near), "比它低": int((near["換算單價"] < unit).sum()),
            "附近有類似價格": bool(near["單價"].head(TOP_N).min() * 0.97 <= unit <= near["單價"].head(TOP_N).max() * 1.03),
            "等效筆數": float(pred["等效筆數"]), "筆數": count,
            "相似成交": near.head(TOP_N), "拆解": breakdown(model, row), "目標": row}
