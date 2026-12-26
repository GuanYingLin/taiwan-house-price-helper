"""排隊設定的測試：沒設定就直接跑，有設定才排隊，而且只刪自己那一行。"""
import json
import threading
import time

import pytest

import build as b


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    """測試時不讀真的設定，免得碰到真的排隊檔。"""
    monkeypatch.delenv("QUEUE_FILE", raising=False)
    monkeypatch.setattr(b, "LOCAL", tmp_path / "local_settings.json")
    monkeypatch.setattr(b.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.05)))


def test_no_setting_runs_at_once(tmp_path):
    """別人下載後什麼都沒設定，要能直接跑，也不留下任何檔案。"""
    with b.heavy("試跑", 1):
        assert b.queue_file() is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("way", ["設定檔", "環境變數"])
def test_line_is_written_then_removed(tmp_path, monkeypatch, way):
    """輪到了就留一行，做完刪掉。"""
    lock = tmp_path / "排隊.txt"
    if way == "設定檔":
        b.LOCAL.write_text(json.dumps({"queue_file": str(lock)}), encoding="utf-8")
    else:
        monkeypatch.setenv("QUEUE_FILE", str(lock))
    with b.heavy("試跑", 1):
        assert "試跑" in lock.read_text(encoding="utf-8")
    assert not lock.exists()


def test_waits_for_others(tmp_path, monkeypatch):
    """別人在用時要等，不能動別人那一行。"""
    lock = tmp_path / "排隊.txt"
    lock.write_text("別人的工作", encoding="utf-8")
    monkeypatch.setenv("QUEUE_FILE", str(lock))
    done = []

    def work():
        with b.heavy("試跑", 1):
            done.append(lock.read_text(encoding="utf-8"))

    job = threading.Thread(target=work)
    job.start()
    job.join(0.4)
    assert job.is_alive() and not done and lock.read_text(encoding="utf-8") == "別人的工作"
    lock.unlink()
    job.join(5)
    assert done and "試跑" in done[0] and not lock.exists()


def test_wrong_folder_is_reported(monkeypatch, tmp_path):
    """設定寫錯資料夾時要講清楚，不能默默不排隊。"""
    monkeypatch.setenv("QUEUE_FILE", str(tmp_path / "沒有這個資料夾" / "排隊.txt"))
    with pytest.raises(SystemExit, match="不存在"):
        b.queue_file()
