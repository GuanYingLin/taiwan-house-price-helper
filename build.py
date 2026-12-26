"""把每個縣市的資料從頭跑到尾，每一步都存檔，斷掉可以從那一步接著做。

執行：python3 build.py <步驟> [縣市…]     不寫縣市＝全部；做過的會跳過，要重做加 --again

步驟（照順序）：
  clean    清洗資料，做每季走勢
  tune     只用舊資料挑設定（新北要先做，資料少的縣市會沿用新北的）
  years    比較 3 年、5 年、2016 年起哪個準（全台一起決定）
  test     用 2026 年的新資料測試準不準（每個縣市只該跑一次）
  score    替有過關的類型打分數、抓怪價
  verify   用特殊關係交易和假怪價驗證
  summary  做全台總表
  maps     從全國界線切出每個縣市的地圖
  road     用真實成交試：填了路名，正常範圍會不會變小（網頁只在真的會變小的地方提示）
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "2")  # 最多 2 個執行緒，要在載入 numpy 之前設定

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine as e  # noqa: E402

LOCAL = e.ROOT / "local_settings.json"  # 只留在自己電腦的設定，不進版本控制
MAP_URL = "https://cdn.jsdelivr.net/npm/taiwan-atlas@2021.9.20/towns-mercator-10t.json"  # 固定版本，重做會一樣
TUNE_CUT, TEST_CUT = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")
HOME = "新北市"  # 資料少的縣市沿用這裡挑好的設定
MIN_TUNE = 300  # 挑設定的成交不到這個數，就不自己挑
MIN_CHECK = 30  # 挑設定、定範圍的成交不到這個數，那種類型就不測
SAMPLE = 1500  # 挑設定時每種類型最多用幾筆
TURN = 6  # 每次排到隊，最多連做幾分鐘就讓給別的專案
YEARS = (3, 5, 0)  # 要比的資料長度；0 = 2016 年起
VERSIONS = ("指定版", "加路段版")


# ---------------------------------------------------------------------------
# 排隊、存檔、讀檔
# ---------------------------------------------------------------------------
def queue_file() -> Path | None:
    """讀出排隊檔的位置（環境變數 QUEUE_FILE，或 local_settings.json 的 queue_file）；沒設定就不排隊。"""
    place = os.environ.get("QUEUE_FILE") or (load_json(LOCAL).get("queue_file") if LOCAL.exists() else None)
    if not place:
        return None
    path = Path(place).expanduser()
    if not path.parent.is_dir():
        raise SystemExit(f"排隊檔的資料夾不存在：{path.parent}，請檢查 QUEUE_FILE 或 local_settings.json")
    return path


@contextmanager
def heavy(what: str, minutes: int):
    """重運算前先排隊：別人在用就等，輪到了留一行字，做完刪掉自己那一行。沒設定排隊檔就直接做。"""
    lock, mine = queue_file(), f"台灣房價助手｜{time.strftime('%H:%M')}｜約 {minutes} 分鐘｜{what}\n"
    while lock:
        try:
            if time.time() - lock.stat().st_mtime < 7200:
                time.sleep(3)
                continue
            lock.unlink(missing_ok=True)  # 超過 2 小時沒更新，視為沒人用
        except FileNotFoundError:
            pass
        try:
            with open(lock, "x", encoding="utf-8") as f:
                f.write(mine)
            break
        except FileExistsError:
            continue
    try:
        yield
    finally:
        if lock and lock.exists() and lock.read_text(encoding="utf-8") == mine:
            lock.unlink()


def save_json(path: Path, data) -> None:
    """把結果存成看得懂的 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_json(path: Path):
    """讀回之前存的 JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def data_end() -> pd.Timestamp:
    """從本期資料夾的名稱讀出：資料登記到哪一天。"""
    last = max(p.name for p in e.RAW.glob("本期_*"))
    return e.roc_date(re.search(r"-(\d+)$", last)[1])


def load_trades(city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """讀某縣市 2016 年起清洗好的資料，分成（一般成交, 特殊關係成交）；後者模型永遠看不到。"""
    df = pd.read_parquet(e.INTERIM / f"{city}.parquet")
    return df[~df["特殊關係"]].reset_index(drop=True), df[df["特殊關係"]].reset_index(drop=True)


def load_settings(city: str, version: str = "設定") -> dict[str, e.Settings]:
    """讀回挑好的設定；version 填「指定版設定」就是不看路段的版本。"""
    return {t: e.Settings(**s) for t, s in load_json(e.PROCESSED / city / "settings.json")[version].items()}


def years_used() -> int:
    """讀回「要用幾年的資料」的決定。"""
    return load_json(e.PROCESSED / "年份比較.json")["採用"]


def era(trades: pd.DataFrame, cut: pd.Timestamp | None, start: pd.Timestamp) -> pd.DataFrame:
    """只留 start 到 cut 之間的成交；cut 不填就是到最新。"""
    keep = trades["交易日"] >= start
    return trades[keep if cut is None else keep & (trades["交易日"] < cut)].reset_index(drop=True)


def now_start(years: int) -> pd.Timestamp:
    """網頁實際用的資料從哪一天開始：資料最後一個月往前推幾年。"""
    return e.window_start(data_end().replace(day=1), years)


# ---------------------------------------------------------------------------
# 清洗與走勢
# ---------------------------------------------------------------------------
def step_clean(city: str) -> str:
    """清洗一個縣市的原始檔，存乾淨資料、清洗紀錄和每季走勢。"""
    out = e.PROCESSED / city
    out.mkdir(parents=True, exist_ok=True)
    e.INTERIM.mkdir(parents=True, exist_ok=True)
    df, log = e.clean(e.load_raw(city), city)
    log.to_csv(out / "清洗紀錄.csv", index=False, encoding="utf-8-sig")
    e.trend(df[~df["特殊關係"]], data_end()).to_parquet(out / "走勢.parquet", index=False)
    df.to_parquet(e.INTERIM / f"{city}.parquet", index=False)
    return f"原始 {log.iloc[0]['剩下幾筆']:,} 筆 → 一般成交 {(~df['特殊關係']).sum():,} 筆、特殊關係 {df['特殊關係'].sum():,} 筆"


# ---------------------------------------------------------------------------
# 挑設定（只用 2025 年底以前）
# ---------------------------------------------------------------------------
def tune_grid(rounds: int) -> list[e.Settings]:
    """隨機產生幾組「多像才算像」的設定來試；亂數種子固定，每次都一樣。"""
    rng, grid = np.random.default_rng(7), [e.Settings()]
    for _ in range(rounds - 1):
        grid.append(e.Settings(
            age=float(rng.choice([3, 5, 8, 12])), area=float(rng.choice([0.15, 0.25, 0.4, 0.6])),
            floor=float(rng.choice([4, 8, 15])), total=float(rng.choice([3, 5, 8, 15])),
            months=float(rng.choice([6, 9, 14, 24])), first=float(rng.choice([1, 2, 4])),
            road=float(rng.choice([1, 2, 4, 6])), building=float(rng.choice([0.5, 1, 2, 4])),
            land=float(rng.choice([0.25, 0.4, 0.7])), k=int(rng.choice([20, 40, 60])),
            prior=float(rng.choice([0.1, 0.3, 0.7, 1.5]))))
    return grid


def tune_kind(trades: pd.DataFrame, kind: str, version: str, start: pd.Timestamp, rounds: int = 24) -> list[dict]:
    """替一種房屋類型試所有設定，回傳每一組的誤差。"""
    old, new = era(trades, TUNE_CUT, start), era(trades, TEST_CUT, TUNE_CUT)
    new = new[new["類型"] == kind]
    new = new.sample(min(SAMPLE, len(new)), random_state=1)
    model, rows = e.fit(old, start=start), []
    for i, st in enumerate(tune_grid(rounds)):
        model.settings[kind] = st if version == "加路段版" else st.without_road()
        err = e.pct_error(new["單價"], np.exp(e.predict(model, new)["log估價"]))
        rows.append({"類型": kind, "版本": version, "組別": i, "筆數": len(new),
                     "誤差中位數": float(np.median(err)), "平均誤差": float(err.clip(max=1).mean()),
                     **asdict(model.settings[kind])})
    return rows


def tune_job(args) -> list[dict]:
    """給平行執行用：自己讀資料，再挑一種類型的設定。"""
    city, kind, version, start = args
    return tune_kind(load_trades(city)[0], kind, version, start)


def pick_settings(rows: list[dict]) -> dict:
    """從試過的設定裡，替每種類型挑誤差最小的，並決定要不要看路段。"""
    fields = list(asdict(e.Settings()))
    kinds = list(dict.fromkeys(r["類型"] for r in rows))

    def best(kind, versions):
        """找出某類型在指定版本裡誤差最小的一組。"""
        return min((r for r in rows if r["類型"] == kind and r["版本"] in versions), key=lambda r: r["誤差中位數"])

    return {"設定": {t: {k: best(t, VERSIONS)[k] for k in fields} for t in kinds},
            "指定版設定": {t: {k: best(t, ("指定版",))[k] for k in fields} for t in kinds},
            "採用版本": {t: best(t, VERSIONS)["版本"] for t in kinds},
            "調設定時的誤差": {v: {t: best(t, (v,))["誤差中位數"] for t in kinds} for v in VERSIONS}}


def step_tune(city: str) -> str:
    """只用 2025 年底以前的資料挑設定；成交太少的類型直接沿用新北的。"""
    trades, _ = load_trades(city)
    size = era(trades, TEST_CUT, TUNE_CUT)["類型"].value_counts()
    own = [t for t in e.TYPES if size.get(t, 0) >= MIN_TUNE or city == HOME]  # 新北是沿用的對象，一律自己挑
    start = e.window_start(TUNE_CUT, 3)
    rows = [r for part in POOL.map(tune_job, [(city, t, v, start) for t in own for v in VERSIONS]) for r in part]
    picked = pick_settings(rows) if rows else {"設定": {}, "指定版設定": {}, "採用版本": {}, "調設定時的誤差": {}}
    if len(own) < len(e.TYPES):
        base = load_json(e.PROCESSED / HOME / "settings.json")
        for name in ("設定", "指定版設定", "採用版本"):
            picked[name] = {t: picked[name].get(t, base[name][t]) for t in e.TYPES}
    if rows:
        pd.DataFrame(rows).to_csv(e.PROCESSED / city / "調設定紀錄.csv", index=False, encoding="utf-8-sig")
    save_json(e.PROCESSED / city / "settings.json", {
        "說明": "只用 2025-12-31 以前的成交挑出來", "沿用新北": [t for t in e.TYPES if t not in own], **picked})
    return f"自己挑：{'、'.join(own) or '無'}；沿用新北：{'、'.join(t for t in e.TYPES if t not in own) or '無'}"


# ---------------------------------------------------------------------------
# 要不要加長年份（只用 2025 年底以前）
# ---------------------------------------------------------------------------
def years_job(args) -> pd.DataFrame:
    """某縣市用某種資料長度，估 2025 下半年的成交，回傳每筆誤差。"""
    city, years = args
    trades, settings = load_trades(city)[0], load_settings(city)
    new = era(trades, TEST_CUT, TUNE_CUT)
    parts = [g.sample(min(SAMPLE, len(g)), random_state=1) for _, g in new.groupby("類型") if len(g) >= MIN_CHECK]
    start = e.window_start(TUNE_CUT, years)
    three = era(trades, TUNE_CUT, e.window_start(TUNE_CUT, 3))["類型"].value_counts()  # 近 3 年就建得起來的類型才比
    parts = [p for p in parts if three.get(p["類型"].iloc[0], 0) >= 100]
    if not parts:
        return pd.DataFrame()
    new = pd.concat(parts)
    model = e.fit(era(trades, TUNE_CUT, start), settings, start)
    return pd.DataFrame({"縣市": city, "類型": new["類型"].to_numpy(), "代號": new["代號"].to_numpy(), "年份": years,
                         "誤差": e.pct_error(new["單價"], np.exp(e.predict(model, new)["log估價"]))})


def step_years(city: str) -> str:
    """一個縣市的三種資料長度各估一次，存下每筆誤差。"""
    err = pd.concat(list(POOL.map(years_job, [(city, y) for y in YEARS])))
    if len(err):
        err.to_parquet(e.INTERIM / f"年份比較_{city}.parquet", index=False)
        return "　".join(f"{y or '2016 起'}：{v:.2%}" for y, v in err.groupby("年份")["誤差"].median().items())
    save_json(e.INTERIM / f"年份比較_{city}.json", "成交太少，不列入")
    return "成交太少，不列入"


def decide_years() -> None:
    """照過關標準決定要不要加長：要明顯更準，而且過半縣市都變準。"""
    err = pd.concat([pd.read_parquet(p) for p in sorted(e.INTERIM.glob("年份比較_*.parquet"))])
    wide = err.pivot(index=["縣市", "類型", "代號"], columns="年份", values="誤差").reset_index()
    result, chosen, best = {}, 3, 0.0
    for years in YEARS[1:]:
        gap = e.compare_error(wide[years].to_numpy(), wide[3].to_numpy())
        by_city = wide.groupby("縣市")[[3, years]].median()
        better = int((by_city[years] < by_city[3]).sum())
        gain = gap["中位數誤差"] - gap["模型誤差"]
        ok = gain >= 0.002 and gap["差距下限"] > 0 and better > len(by_city) / 2
        result[str(years) if years else "2016年起"] = {
            "誤差": gap["模型誤差"], "近3年誤差": gap["中位數誤差"], "變準多少": gain, "差距下限": gap["差距下限"],
            "差距上限": gap["差距上限"], "變準的縣市": better, "比了幾個縣市": len(by_city), "符合加長條件": bool(ok)}
        if ok and gain > best:
            chosen, best = years, gain
    save_json(e.PROCESSED / "年份比較.json", {
        "說明": "只用 2025-12-31 以前的成交決定；0 代表 2016 年起", "採用": chosen, "比了幾筆": len(wide), "結果": result,
        "各縣市": {c: {str(y): float(v) for y, v in r.items()} for c, r in wide.groupby("縣市")[list(YEARS)].median().iterrows()},
        "各類型": {c: {str(y): float(v) for y, v in r.items()} for c, r in wide.groupby("類型")[list(YEARS)].median().iterrows()}})
    print(json.dumps(load_json(e.PROCESSED / "年份比較.json"), ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------
# 正式測試
# ---------------------------------------------------------------------------
def forward_bounds(trades: pd.DataFrame, settings: dict, start: pd.Timestamp) -> dict:
    """用 2025 上半年以前估 2025 下半年，看「往後估」會差多少，定出合理範圍的界線。"""
    model = e.fit(era(trades, TUNE_CUT, start), settings, start)
    new = era(trades, TEST_CUT, TUNE_CUT)
    new = new[new["類型"].isin(model.types)].reset_index(drop=True)
    return e.ruler(e.calibrate(model, new, e.predict(model, new)))


def testable(trades: pd.DataFrame, start_tune: pd.Timestamp, start_test: pd.Timestamp) -> list[str]:
    """看哪些類型的資料夠建模、夠定範圍、也夠測試。"""
    def size(cut, start):
        """某段期間每種類型有幾筆。"""
        return era(trades, cut, start)["類型"].value_counts()

    a, b, c = size(TUNE_CUT, start_tune), size(TEST_CUT, TUNE_CUT), size(TEST_CUT, start_test)
    n = size(None, TEST_CUT)
    return [t for t in e.TYPES if a.get(t, 0) >= 100 and b.get(t, 0) >= MIN_CHECK and c.get(t, 0) >= 100
            and n.get(t, 0) >= e.MIN_TEST]


def test_version(trades: pd.DataFrame, settings: dict, start_tune, start_test, new: pd.DataFrame) -> pd.DataFrame:
    """用某一版設定，把 2026 年的每筆成交估一次，並和合理範圍比。"""
    model = e.with_bounds(e.fit(era(trades, TEST_CUT, start_test), settings, start_test),
                          forward_bounds(trades, settings, start_tune))
    return e.score(model, new, e.predict(model, new))


def test_job(args) -> pd.DataFrame:
    """給平行執行用：自己讀資料，再測一個版本。"""
    city, version, start_tune, start_test, kinds = args
    trades = load_trades(city)[0]
    trades = trades[trades["類型"].isin(kinds)].reset_index(drop=True)
    return test_version(trades, load_settings(city, version), start_tune, start_test, era(trades, None, TEST_CUT))


def report_test(old: pd.DataFrame, new: pd.DataFrame, scored: dict[str, pd.DataFrame], everything: pd.DataFrame) -> dict:
    """把測試結果整理成表：每種類型、每個行政區，各和中位數比。"""
    rivals = {"中位數": e.pct_error(new["單價"], e.median_baseline(old, new)),
              "近12月中位數": e.pct_error(new["單價"], e.median_baseline(old, new, months=12))}
    errors = {v: e.pct_error(new["單價"], s["估價"]) for v, s in scored.items()}
    main = scored["採用版"]
    inside = main["單價"].between(main["下限"], main["上限"]).to_numpy()
    result = {"建模筆數": len(old), "測試筆數": len(new),
              "測試期間": [str(new["交易日"].min().date()), str(new["交易日"].max().date())], "類型": {}, "行政區": []}
    for kind in (*e.TYPES, "全部"):
        m = (new["類型"] == kind).to_numpy() if kind != "全部" else np.ones(len(new), bool)
        if not m.any():
            result["類型"][kind] = {"筆數": int((everything["類型"] == kind).sum())}
            continue
        result["類型"][kind] = {
            "筆數": int(m.sum()), "採用版": e.compare_error(errors["採用版"][m], rivals["中位數"][m]),
            "指定版": e.compare_error(errors["指定版"][m], rivals["中位數"][m]),
            "對近12月中位數": e.compare_error(errors["採用版"][m], rivals["近12月中位數"][m]),
            "合理範圍命中率": float(inside[m].mean()),
            "範圍寬度": float(((main["上限"] - main["下限"]) / main["估價"])[m].median())}
    for (zone, kind), idx in new.groupby(["行政區", "類型"]).groups.items():
        if len(idx) >= 30:
            result["行政區"].append({"行政區": zone, "類型": kind, "測試筆數": len(idx),
                                  "模型誤差": float(np.median(errors["採用版"][idx])),
                                  "中位數誤差": float(np.median(rivals["中位數"][idx])),
                                  "合理範圍命中率": float(inside[idx].mean())})
    return result


def step_test(city: str) -> str:
    """正式測試：用 2025 年底以前的成交，估 2026 年的成交，和該區中位數比。每個縣市只跑一次。"""
    trades, years = load_trades(city)[0], years_used()
    starts = e.window_start(TUNE_CUT, years), e.window_start(TEST_CUT, years)
    kinds, everything = testable(trades, *starts), era(trades, None, TEST_CUT)
    if kinds:
        jobs = [(city, v, *starts, kinds) for v in ("設定", "指定版設定")]
        scored = dict(zip(("採用版", "指定版"), POOL.map(test_job, jobs)))
        part = trades[trades["類型"].isin(kinds)].reset_index(drop=True)
        result = report_test(era(part, TEST_CUT, starts[1]), era(part, None, TEST_CUT), scored, everything)
    else:
        result = {"測試筆數": 0, "類型": {t: {"筆數": int((everything["類型"] == t).sum())} for t in e.TYPES}, "行政區": []}
    result["結論"] = {t: e.judge(result["類型"][t]) for t in e.TYPES}
    save_json(e.PROCESSED / city / "測試結果.json", result)
    return "　".join(f"{t} {r['程度']}" + (f" {result['類型'][t]['採用版']['模型誤差']:.1%}" if "採用版" in result["類型"][t] else "")
                    for t, r in result["結論"].items())


# ---------------------------------------------------------------------------
# 抓怪價與驗證（只做過關的類型）
# ---------------------------------------------------------------------------
def open_kinds(city: str) -> list[str]:
    """讀測試結果，列出這個縣市有過關的類型。"""
    return [t for t, r in load_json(e.PROCESSED / city / "測試結果.json")["結論"].items() if r["開放"]]


def list_model(trades: pd.DataFrame, settings: dict, start: pd.Timestamp) -> tuple[e.Model, pd.DataFrame]:
    """用全部一般成交互相對照（每筆估價時排除自己），定出清單用的範圍。"""
    model = e.fit(trades, settings, start)
    pred = e.predict(model, trades)
    return e.calibrate(model, trades, pred), pred


def score_job(args) -> dict:
    """給平行執行用：定出「往後估」的範圍界線。"""
    city, version, kinds, start = args
    trades = load_trades(city)[0]
    return forward_bounds(trades[trades["類型"].isin(kinds)].reset_index(drop=True), load_settings(city, version), start)


def step_score(city: str) -> str:
    """替過關的類型抓怪價並寫上原因；都沒過關就不做。"""
    kinds, years = open_kinds(city), years_used()
    if not kinds:
        for name in ("scored.parquet", "bounds.json"):
            (e.PROCESSED / city / name).unlink(missing_ok=True)
        return "沒有過關的類型，只顯示行情和走勢"
    start, start_tune = now_start(years), e.window_start(TUNE_CUT, years)
    trades = load_trades(city)[0]
    trades = era(trades[trades["類型"].isin(kinds)], None, start)
    waiting = [POOL.submit(score_job, (city, v, kinds, start_tune)) for v in ("設定", "指定版設定")]
    model, pred = list_model(trades, load_settings(city), start)
    scored = e.explain_odd(model, e.score(model, trades, pred), e.Reference.build(trades))
    scored.drop(columns=["特殊關係"]).to_parquet(e.PROCESSED / city / "scored.parquet", index=False)
    save_json(e.PROCESSED / city / "bounds.json", {
        "起算日": str(start.date()), "清單": e.ruler(model), "往後估": waiting[0].result(), "往後估_不看路段": waiting[1].result()})
    odd = scored[scored["怪價"] != ""]
    return f"{len(scored):,} 筆一般成交，值得查 {len(odd):,} 筆（先查 {(odd['查證順序'] == '先查').sum():,}）"


def check(model: e.Model, trades: pd.DataFrame, special: pd.DataFrame, normal: pd.DataFrame) -> dict:
    """兩種驗證：沒給模型看過的特殊關係交易、人工造的 100 筆假怪價，都和一般成交比。"""
    zone = normal.groupby(["行政區", "類型"])["單價"].median().to_dict()
    city = normal.groupby("類型")["單價"].median().to_dict()

    def ratio(df):
        """只用該區中位數當估價時，實際單價偏離幾成（取對數）。"""
        return np.log(df["單價"] / [zone.get((d, t), city[t]) for d, t in zip(df["行政區"], df["類型"])])

    n_ratio = ratio(normal)
    cut = np.quantile(n_ratio, [(normal["怪價"] == "偏低").mean(), 1 - (normal["怪價"] == "偏高").mean()])

    def simple(df):
        """用中位數法抓，誤標率調到和模型一樣，比較才公平。"""
        r = ratio(df)
        return (r < cut[0]) | (r > cut[1])

    def rates(df):
        """算這一群有幾成被標成偏低、偏高，和落在合理範圍外。"""
        return {"筆數": len(df), "偏低": float((df["怪價"] == "偏低").mean()), "偏高": float((df["怪價"] == "偏高").mean()),
                "低於合理範圍": float((df["單價"] < df["下限"]).mean()),
                "沒標到的在合理範圍內": float(df["單價"].between(df["下限"], df["上限"])[df["怪價"] == ""].mean()),
                "中位偏離": float(df["偏離"].median())}

    result = {"特殊關係": {"特殊關係": {"筆數": len(special)}}}
    if len(special):
        rel = e.score(model, special)
        result["特殊關係"] = {
            "特殊關係": rates(rel), "一般成交": rates(normal),
            "分辨力": e.auc(-rel["強度"].to_numpy(), -normal["強度"].to_numpy()),
            "中位數法分辨力": e.auc(-ratio(rel).to_numpy(), -n_ratio.to_numpy()), "中位數法抓到": float(simple(rel).mean()),
            "各類型": {t: {"特殊關係": rates(rel[rel["類型"] == t]), "一般成交": rates(normal[normal["類型"] == t])}
                    for t in model.types if (rel["類型"] == t).any()}}
    fake, control = e.make_fakes(trades)
    fake, control = e.score(model, fake), e.score(model, control)
    result["假怪價"] = {"總共": len(fake), "抓到": int((fake["怪價"] != "").sum()), "中位數法抓到": int(simple(fake).sum()),
                     "對照組": len(control), "誤標": int((control["怪價"] != "").sum()),
                     "各種": {k: {"造了": len(g), "抓到": int((g["怪價"] != "").sum()), "中位數法抓到": int(simple(g).sum())}
                             for k, g in fake.groupby("假怪價", sort=False)}}
    return result


def step_verify(city: str) -> str:
    """用特殊關係交易和假怪價，驗證過關的類型抓不抓得到。"""
    path = e.PROCESSED / city / "驗證結果.json"
    if not open_kinds(city):
        path.unlink(missing_ok=True)
        return "沒有過關的類型，不用驗證"
    normal, start = pd.read_parquet(e.PROCESSED / city / "scored.parquet"), now_start(years_used())
    trades, special = (era(df[df["類型"].isin(open_kinds(city))], None, start) for df in load_trades(city))
    model = e.with_bounds(e.fit(trades, load_settings(city), start), load_json(e.PROCESSED / city / "bounds.json")["清單"])
    result = check(model, trades, special, normal)
    save_json(path, result)
    rel, fake = result["特殊關係"], result["假怪價"]
    hit = f"{rel['特殊關係']['偏低'] + rel['特殊關係']['偏高']:.0%}" if "一般成交" in rel else "沒有資料"
    return f"特殊關係 {rel['特殊關係']['筆數']:,} 筆標出 {hit}；假怪價 {fake['抓到']}／{fake['總共']}，誤標 {fake['誤標']}"


# ---------------------------------------------------------------------------
# 全台總表與地圖
# ---------------------------------------------------------------------------
def step_summary() -> None:
    """把每個縣市的測試結論、成交筆數、怪價筆數整理成一張總表，網頁一打開先讀這個。"""
    rows = []
    for city in e.CITIES:
        folder = e.PROCESSED / city
        tested, log = load_json(folder / "測試結果.json"), pd.read_csv(folder / "清洗紀錄.csv")
        odd = pd.read_parquet(folder / "scored.parquet", columns=["怪價"]) if (folder / "scored.parquet").exists() else None
        rows.append({"縣市": city, "清洗後筆數": int(log.iloc[-1]["剩下幾筆"]), "原始筆數": int(log.iloc[0]["剩下幾筆"]),
                     "估價筆數": 0 if odd is None else len(odd), "值得查": 0 if odd is None else int((odd["怪價"] != "").sum()),
                     "類型": {t: {**tested["結論"][t], "測試筆數": tested["類型"][t]["筆數"],
                                "工具誤差": tested["類型"][t].get("採用版", {}).get("模型誤差"),
                                "中位數誤差": tested["類型"][t].get("採用版", {}).get("中位數誤差"),
                                "合理範圍命中率": tested["類型"][t].get("合理範圍命中率")} for t in e.TYPES}})
    fetched = pd.read_csv(e.RAW / "manifest.csv")["下載時間"].max()[:10]
    save_json(e.PROCESSED / "全台總表.json", {"資料到": str(data_end().date()), "下載日期": fetched, "用幾年": years_used(),
                                          "估價資料起": str(now_start(years_used()).date()), "縣市": rows})
    print("全台總表完成")


def cover_without_road(city: str) -> dict[str, float]:
    """用正式測試的同一批成交，算未填路段的版本有多少成交落在區間內（正式測試只存了有路段的版本）。"""
    trades, years = load_trades(city)[0], years_used()
    starts = e.window_start(TUNE_CUT, years), e.window_start(TEST_CUT, years)
    kinds = testable(trades, *starts)
    trades = trades[trades["類型"].isin(kinds)].reset_index(drop=True)
    new = era(trades, None, TEST_CUT)
    scored = test_version(trades, load_settings(city, "指定版設定"), *starts, new)
    inside = scored["單價"].between(scored["下限"], scored["上限"])
    return {t: float(inside[(new["類型"] == t).to_numpy()].mean()) for t in kinds}


def road_job(city: str) -> dict:
    """每種過關的類型抽 60 筆真實成交，當成要查的房子，比填路名和不填路名哪個範圍小；這幾筆不放進模型。"""
    result, kinds = {}, open_kinds(city)
    if not kinds:
        return result
    cover = cover_without_road(city)
    deals, bounds = pd.read_parquet(e.PROCESSED / city / "scored.parquet"), load_json(e.PROCESSED / city / "bounds.json")
    for kind in kinds:
        trades = deals[deals["類型"] == kind]
        size = trades.groupby("行政區")["代號"].transform("size")
        houses = trades[size >= e.MIN_ZONE]
        houses = houses.sample(min(60, len(houses)), random_state=3)
        rest = trades[~trades["代號"].isin(houses["代號"])]
        models = [e.with_bounds(e.fit(rest, load_settings(city, v), bounds["起算日"]), bounds[r])
                  for v, r in (("設定", "往後估"), ("指定版設定", "往後估_不看路段"))]
        smaller = []
        for _, h in houses.iterrows():
            ask = {"行政區": h["行政區"], "類型": kind, "屋齡": h["屋齡"], "坪數": h["坪數"], "土地坪": h["土地坪"], "樓層": h["樓層"],
                   "總樓層": h["總樓層"], "開價": h["總價"], "車位價": h["車位價"]}
            a, b = e.quote(models[0], ask | {"路段": h["路段"]}), e.quote(models[1], ask)
            if a["可以估"] and b["可以估"]:
                smaller.append(a["上限"] - a["下限"] < b["上限"] - b["下限"])
        share, n = float(np.mean(smaller)), len(smaller)
        result[kind] = {"筆數": n, "變小的比例": share, "通常會變小": bool(share - 1.96 * (0.25 / n) ** 0.5 > 0.5),
                        "未填路段涵蓋率": cover[kind]}
    return result


def step_road() -> None:
    """看每個縣市、每種類型填了路名後，範圍是不是明顯超過一半會變小。"""
    with ProcessPoolExecutor(2) as pool, heavy("路名比較", 5):
        result = dict(zip(e.CITIES, pool.map(road_job, e.CITIES)))
    total = sum(r["筆數"] for kinds in result.values() for r in kinds.values())
    small = sum(r["筆數"] * r["變小的比例"] for kinds in result.values() for r in kinds.values())
    save_json(e.PROCESSED / "路名比較.json", {
        "說明": "抽真實成交當成要查的房子，比填路名和不填路名的正常範圍；變小的比例明顯超過一半（95% 信賴區間）才算「通常會變小」。未填路段涵蓋率：正式測試的成交有多少落在區間內",
        "總共": total, "全部變小的比例": small / total, "結果": result})
    print(f"{total:,} 筆裡 {small / total:.0%} 範圍變小")


def step_maps() -> None:
    """下載 taiwan-atlas 的全國行政區界線，切出每個縣市自己的小檔案。"""
    with urllib.request.urlopen(MAP_URL, timeout=60) as r:
        topo = json.load(r)
    (sx, sy), (tx, ty) = topo["transform"]["scale"], topo["transform"]["translate"]
    arcs = []
    for arc in topo["arcs"]:
        steps = np.cumsum(np.array(arc, dtype=float), axis=0)
        arcs.append([[round(x * sx + tx, 2), round(y * sy + ty, 2)] for x, y in steps])

    def ring(ids):
        """把幾段界線接成一圈。"""
        out = []
        for i in ids:
            part = arcs[i] if i >= 0 else arcs[~i][::-1]
            out += part[1:] if out else part
        return out

    towns = {}
    for g in topo["objects"]["towns"]["geometries"]:
        polys = g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]
        towns.setdefault(e.same_name(g["properties"]["COUNTYNAME"]), []).append(
            {"type": "Feature", "properties": {"行政區": e.same_name(g["properties"]["TOWNNAME"])},
             "geometry": {"type": "MultiPolygon", "coordinates": [[ring(r) for r in poly] for poly in polys]}})
    folder = e.ROOT / "data/ref/行政區"
    folder.mkdir(parents=True, exist_ok=True)
    for city in e.CITIES:
        (folder / f"{city}.json").write_text(json.dumps(
            {"type": "FeatureCollection", "features": towns[city]}, ensure_ascii=False), encoding="utf-8")
    print({c: len(towns[c]) for c in e.CITIES})


# 步驟：（函式, 做完會留下的檔案）
CITY_STEPS = {
    "clean": (step_clean, lambda c: e.INTERIM / f"{c}.parquet"),
    "tune": (step_tune, lambda c: e.PROCESSED / c / "settings.json"),
    "years": (step_years, lambda c: e.INTERIM / f"年份比較_{c}.parquet"),
    "test": (step_test, lambda c: e.PROCESSED / c / "測試結果.json"),
    "score": (step_score, lambda c: e.PROCESSED / c / "bounds.json"),
    "verify": (step_verify, lambda c: e.PROCESSED / c / "驗證結果.json"),
}
WHOLE_STEPS = {"summary": step_summary, "maps": step_maps, "road": step_road}


def main(args: list[str]) -> None:
    """看要跑哪一步、哪些縣市；一次只處理一個縣市，排到隊就連做幾分鐘再讓出來。"""
    global POOL
    again, args = "--again" in args, [a for a in args if a != "--again"]
    name, cities = (args[0] if args else ""), args[1:]
    if name in WHOLE_STEPS:
        return WHOLE_STEPS[name]()
    if name not in CITY_STEPS or any(c not in e.CITIES for c in cities):
        raise SystemExit(__doc__)
    func, made = CITY_STEPS[name]
    todo = sorted(cities or e.CITIES, key=lambda c: c != HOME)  # 新北先做，其他縣市可能要沿用它的設定
    todo = [c for c in todo if again or not made(c).exists()]
    with ProcessPoolExecutor(2) as POOL:
        while todo:
            with heavy(f"{name} {todo[0]}等 {len(todo)} 個縣市（一次一個，約 {TURN} 分鐘就讓出）", TURN):
                turn = time.time()
                while todo and time.time() - turn < (TURN - 1) * 60:
                    city, began = todo.pop(0), time.time()
                    print(f"{name} {city}：{func(city)}（{time.time() - began:.0f} 秒）", flush=True)
            time.sleep(5)  # 讓出來，別的專案可以插隊
    if name == "years":
        decide_years()


if __name__ == "__main__":
    main(sys.argv[1:])
