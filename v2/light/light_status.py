"""조명 상태 값."""

from enum import Enum


class LightStatus(Enum):
    """조명 상태. 값(value)은 화면·슬랙·CSV에 그대로 보여줄 한국어 이름이다 (SeatState와 같은 방식)."""

    ON = "켜짐"
    OFF = "꺼짐"
    # 판정용·예비 카메라가 모두 빠져서 판단할 수 없을 때.
    # "꺼짐"으로 처리하면 카메라 고장이 "불 꺼짐"처럼 보이므로 따로 둔다.
    UNKNOWN = "알 수 없음"
