"""
질문용 명령(scripts/ask.py) 테스트. 가짜 기록을 SQLite에 넣고 답을 읽는다.

실행 (v2 폴더에서):
    uv run python -m pytest tests/test_ask.py
"""

from datetime import datetime, timedelta

from scripts.ask import ask_room, render
from storage import RecordStore

START = datetime(2026, 12, 17, 12, 9, 26)


def store_with(counts, presence="사람 있음", light="켜짐", changes=()):
    """START부터 10초마다 인원 counts를 기록한 DB."""
    store = RecordStore(":memory:")
    run = store.start_run("304", START, "shadow", {}, None)
    for target, at, before, after in changes:
        store.add_state_change(run, "304", at, target, before, after)
    for i, n in enumerate(counts):
        detail = None if n is None else {"seated": n, "zones": {}, "seats": [str(k) for k in range(n)]}
        store.add_observation(run, "304", START + timedelta(seconds=10 * (i + 1)), n or 0, [], light, light,
                              presence, True, 100, n, detail)
    return store


def test_latest_count_and_recent_range():
    store = store_with([2, 2, 0, 2, 2, 1])
    a = ask_room(store.conn, "304", START + timedelta(minutes=5))
    assert a.headcount == 1 and a.recent_counts == [2, 2, 0, 2, 2, 1]
    text = render(a)
    assert "인원: 1명" in text and "0~2명 (가운데 값 2명)" in text
    assert "마지막 판정이 4분 전" in text          # 마지막 판정 12:10:26, 물은 시각 12:14:26


def test_state_right_after_restart_is_not_called_its_start():
    # 재시작 30초 뒤 "알 수 없음 → 사람 있음"은 시작 시각이 아니다
    changes = [("presence", START + timedelta(seconds=30), "알 수 없음", "사람 있음")]
    store = store_with([1] * 6, changes=changes)
    text = render(ask_room(store.conn, "304", START + timedelta(minutes=1)))
    assert "재시작 12:09 때 이미 이 상태, 시작 시각 모름" in text
    assert "12:09부터" not in text


def test_state_change_well_after_restart_gives_since():
    changes = [("light", START + timedelta(minutes=10), "꺼짐", "켜짐")]
    store = store_with([1] * 70, changes=changes)
    text = render(ask_room(store.conn, "304", START + timedelta(minutes=11, seconds=40)))
    assert "조명: 켜짐 (12:19부터, 1분째)" in text


def test_records_before_headcount_say_unknown_not_zero():
    store = store_with([None, None])
    text = render(ask_room(store.conn, "304", START + timedelta(seconds=20)))
    assert "인원: 모름" in text and "0명" not in text


def test_no_record_before_the_time():
    store = store_with([1])
    assert ask_room(store.conn, "304", START) is None
