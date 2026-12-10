"""실행 (저장소 루트에서): uv run python -m pytest finetune/class_state"""

from finetune.class_state.prompt import answer_json, build_prompt


def test_front_hint_line_only_when_given():
    assert "People detector" in build_prompt(True, "DESKTOP", 0)
    assert "People detector" not in build_prompt(True, "DESKTOP", None)


def test_schedule_hint_text_and_answer():
    assert "a class is scheduled now" in build_prompt(True, "OFF", 1)
    assert "no class is scheduled now" in build_prompt(False, "OFF", 1)
    assert answer_json("수업") == '{"state": "CLASS"}'
    assert answer_json("모름") == '{"state": "UNKNOWN"}'
