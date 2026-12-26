"""從內政部實價登錄官方網站下載 22 縣市的買賣資料，下載過的不重抓。

執行：python3 download.py          （先列出大小與硬碟剩餘空間，再下載）
      python3 download.py --size   （只看大小，不下載）
來源：https://plvr.land.moi.gov.tw/DownloadOpenData （內政部不動產成交案件實際資訊 Open Data）
官方每一季（和每一旬）有一個壓縮包，裡面有全部縣市；這裡只取出「不動產買賣」檔，壓縮後存放，整包不留。
"""
from __future__ import annotations

import csv
import gzip
import io
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from engine import CITIES

BASE = "https://plvr.land.moi.gov.tw"
RAW = Path(__file__).with_name("data") / "raw"
LAST_SEASON = (115, 3)  # 官方已經出整季檔的最新一季；新的一季出來後改這裡
SEASONS = [f"{y}S{q}" for y in range(105, LAST_SEASON[0] + 1) for q in (1, 2, 3, 4) if (y, q) <= LAST_SEASON]
MIN_FREE = 5e9  # 硬碟剩不到 5 GB 就停


def fetch(url: str, head_only: bool = False, tries: int = 4):
    """抓一個官方網址，失敗會重試；head_only 時只回傳檔案大小。"""
    for i in range(tries):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                size = int(r.headers.get("Content-Length") or 0)
                if head_only:
                    return size
                body = r.read()
            if size and size != len(body):
                raise OSError(f"只收到 {len(body)}／{size}")
            return body
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def recent_periods() -> list[str]:
    """讀官方「前期下載」清單，回傳最新一季之後的旬檔代號。"""
    page = fetch(f"{BASE}/DownloadHistory_ajax_list").decode("utf-8")
    first = (LAST_SEASON[0] + 1911) * 100 + LAST_SEASON[1] * 3 + 1  # 整季檔之後的第一個月，更早的旬檔已經含在整季檔裡
    if LAST_SEASON[1] == 4:
        first = (LAST_SEASON[0] + 1912) * 100 + 1
    return sorted(p for p in set(re.findall(r"downloadLast\('(\d+)'\)", page)) if int(p[:6]) >= first)


def current_period() -> str:
    """讀官方「本期下載」頁，回傳本期資料的登記日期範圍（拿來當資料夾名稱）。"""
    page = fetch(f"{BASE}/Download_ajax_active").decode("utf-8")
    m = re.search(r"登記日期\s*(\d+)年(\d+)月(\d+)日至\s*(\d+)年(\d+)月(\d+)日之買賣", page)
    return "本期_{}{:02d}{:02d}-{}{:02d}{:02d}".format(*map(int, m.groups()))


def plan() -> list[tuple[str, str]]:
    """列出要抓的壓縮包：（資料夾, 網址）。"""
    jobs = [(s, f"{BASE}//DownloadSeason?season={s}&type=zip&fileName=lvr_landcsv.zip") for s in SEASONS]
    jobs += [(f"旬檔_{p}", f"{BASE}/DownloadHistory?type=history&fileName={p}") for p in recent_periods()]
    return jobs + [(current_period(), f"{BASE}/Download?type=zip&fileName=lvr_landcsv.zip")]


def file_name(code: str) -> str:
    """某縣市買賣檔的官方檔名；存檔時加壓縮。"""
    return f"{code}_lvr_land_A.csv"


def save(folder: str, url: str) -> list[tuple]:
    """抓一個壓縮包，取出每個縣市的買賣檔存進 data/raw；已經抓過就跳過。"""
    out = RAW / folder
    if (out / "完成.txt").exists():
        return []
    if shutil.disk_usage(RAW).free < MIN_FREE:
        raise SystemExit("硬碟空間不足 5 GB，停止下載")
    rows, missing = [], []
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(fetch(url))) as z:
        inside = {Path(n).name.lower(): n for n in z.namelist()}
        for city, code in CITIES.items():
            name = inside.get(file_name(code).lower())
            if name is None:
                missing.append(city)  # 離島有時整旬沒有成交，官方就不放檔
                continue
            data = z.read(name)
            if not data.lstrip(b"\xef\xbb\xbf").startswith(("鄉鎮市區".encode(), "編號".encode())):
                raise SystemExit(f"{folder}/{name} 不是預期的官方資料格式，停止")
            with gzip.GzipFile(out / f"{file_name(code)}.gz", "wb", mtime=0) as f:
                f.write(data)
            rows.append((folder, file_name(code), url, len(data), time.strftime("%Y-%m-%d %H:%M:%S")))
    (out / "完成.txt").write_text("沒有檔案的縣市：" + ("、".join(missing) or "無"), encoding="utf-8")
    print(f"完成 {folder}：{len(rows)} 個縣市" + (f"（沒有 {'、'.join(missing)}）" if missing else ""), flush=True)
    return rows


def main() -> None:
    """先報大小和硬碟空間，再一個一個下載，並把來源記到 manifest.csv。"""
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = plan()
    sizes = [fetch(url, head_only=True) for _, url in jobs]
    print(f"共 {len(jobs)} 個壓縮包、{sum(sizes) / 1e6:.0f} MB；硬碟剩 {shutil.disk_usage(RAW).free / 1e9:.0f} GB", flush=True)
    if "--size" in sys.argv:
        return
    path = RAW / "manifest.csv"
    for folder, url in jobs:
        rows, fresh = save(folder, url), not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(["資料夾", "檔名", "網址", "位元組（解壓後）", "下載時間"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
