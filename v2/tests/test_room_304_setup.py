"""
304호 준비 (2026-12-09) 시험: 카메라별 사진 크기, 304호 매핑, 새 좌석 적용.

새 좌석 적용은 실제 config/classroom_304.json을 건드리지 않도록 임시 폴더의 사본에 쓴다.
    cd v2 && uv run python -m pytest tests/test_room_304_setup.py -v
"""

import json
from datetime import date

import pytest

from detect.person_detector import Detection
from frames.camera_mapping import CameraMapping
from presence.person_count import count_people
from scripts import roi_draw_pack
from seat.seat_roi_loader import build_seat_rois, load_seat_image_sizes

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_카메라별_사진_크기():
    assert load_seat_image_sizes("301")["CCTV 1"] == (1920, 1080)
    assert load_seat_image_sizes("304")["CCTV 1"] == (2688, 1520)


def test_304호_폴더_매핑():
    assert CameraMapping.from_file().folders_on("304", date(2026, 10, 15)) == {
        "cam1": "CCTV 1", "cam2": "CCTV 2", "cam3": "CCTV 3"}


def test_304호_뼈대는_좌석이_없어도_읽힌다():
    config = json.loads((roi_draw_pack.V2 / "config" / "classroom_304.json").read_text(encoding="utf-8"))
    assert build_seat_rois(config) == {} or all(build_seat_rois(config).values())


def test_사진_크기는_카메라별_기준으로_확인():
    rois = {"CCTV 1": {"1": SQUARE}}
    det = {"CCTV 1": [Detection(3, 3, 7, 7, 0.9)]}
    # 304호 크기를 알려 주면 통과
    result = count_people(det, rois, {}, image_sizes={"CCTV 1": (2688, 1520)},
                          seat_image_sizes={"CCTV 1": (2688, 1520)})
    assert result.seated == 1
    # 알려 주지 않으면 301호 기본값(1920x1080)과 달라 멈춘다
    with pytest.raises(ValueError):
        count_people(det, rois, {}, image_sizes={"CCTV 1": (2688, 1520)})


@pytest.fixture
def temp_classroom(tmp_path, monkeypatch):
    """좌석이 없는 카메라 2대짜리 임시 classroom_999.json."""
    config = {"classrooms": [{"id": 999, "name": "시험", "cameras": [
        {"name": "CCTV 1", "image_size": [2688, 1520], "seat_ids": [], "seat_lines": {}},
        {"name": "CCTV 2", "image_size": [2688, 1520], "seat_ids": ["5"], "seat_lines": {"5": SQUARE}},
    ]}]}
    path = tmp_path / "classroom_999.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(roi_draw_pack, "classroom_path", lambda room: path)
    return path


def drawn(seats, camera="CCTV 1", size=(2688, 1520)):
    return {"kind": "seats", "room": "999", "camera": camera, "photo": "x.jpg", "image_size": list(size),
            "new_seats": True, "zones": seats}


def test_새_좌석은_그린_번호가_seat_ids가_된다(temp_classroom):
    roi_draw_pack.apply_seats(drawn({"10": SQUARE, "2": SQUARE, "7": []}))   # 7번은 번호만 만들고 안 그림 → 뺀다
    cam = json.loads(temp_classroom.read_text(encoding="utf-8"))["classrooms"][0]["cameras"][0]
    assert cam["seat_ids"] == ["2", "10"]          # 숫자 순서
    assert set(cam["seat_lines"]) == {"2", "10"}


def test_새_좌석_점이_3개_미만이면_멈춤(temp_classroom):
    with pytest.raises(SystemExit):
        roi_draw_pack.apply_seats(drawn({"1": [[0, 0], [5, 5]]}))


def test_새_좌석_사진_크기가_다르면_멈춤(temp_classroom):
    with pytest.raises(SystemExit):
        roi_draw_pack.apply_seats(drawn({"1": SQUARE}, size=(1920, 1080)))


def test_좌석이_있는_카메라는_번호_목록을_바꾸지_않음(temp_classroom):
    with pytest.raises(SystemExit):
        roi_draw_pack.apply_seats(drawn({"5": SQUARE, "6": SQUARE}, camera="CCTV 2"))
