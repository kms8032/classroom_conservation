"""시간표 + 모니터 조합 규칙 (scripts/class_rule_monitor_eval.py). 실행: uv run python -m pytest tests/test_class_rule_monitor.py"""

from scripts.class_rule_monitor_eval import rules


def test_main_rule_overrides_timetable_both_ways():
    assert rules(True, "DESKTOP")["T±M"] is True       # 시간표 안 + 모니터 켜짐 → 수업
    assert rules(True, "OFF")["T±M"] is False          # 시간표 안이어도 모니터 꺼짐 → 자습 (수업 취소)
    assert rules(False, "CONTENT")["T±M"] is True      # 시간표 밖이어도 수업 자료 → 수업 (늦게 끝남·추가 수업)
    assert rules(False, "DESKTOP")["T±M"] is False     # 시간표 밖 바탕화면은 자습 (모니터를 켜 두고 가는 경우가 많음)


def test_unknown_monitor_falls_back_safely():
    assert rules(True, "UNKNOWN")["T±M"] is True       # 카메라가 빠지면 시간표를 따른다
    assert rules(False, "UNKNOWN")["T±M"] is False


def test_front_zone_person_means_class():
    assert rules(False, "DESKTOP", 1)["T±M+Z"] is True      # 시간표 밖이어도 교탁·복도에 사람 → 수업
    assert rules(True, "OFF", 0)["T±M+Z"] is False          # 구역이 비어 있으면 T±M 그대로
    assert "T±M+Z" not in rules(True, "OFF")                # 구역 정보가 없으면 만들지 않음
