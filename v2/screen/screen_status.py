"""화면 상태 값."""

from enum import Enum


class ScreenStatus(Enum):
    """중앙 모니터 상태. 값(value)은 화면·슬랙·CSV에 그대로 보여줄 한국어 이름이다 (LightStatus와 같은 방식).

    정답 라벨의 영어 이름(OFF / DESKTOP / CONTENT)과 짝을 맞추려고 label 속성을 둔다.
    """

    OFF = "꺼짐"
    DESKTOP = "바탕화면"     # 켜져 있지만 수업 자료가 아님 (바탕화면, 잠금화면, 빈 창)
    CONTENT = "수업 자료"    # 판서, 슬라이드, 코드, 문서, 영상
    # 광각 카메라가 빠졌거나, 켜짐/꺼짐 기준값만 있고 자료 구분 기준값이 없을 때.
    # "꺼짐"으로 처리하면 카메라 고장이 "모니터 꺼짐"처럼 보이므로 따로 둔다.
    UNKNOWN = "알 수 없음"

    @property
    def label(self) -> str:
        return self.name

    @property
    def is_on(self) -> bool | None:
        if self is ScreenStatus.UNKNOWN:
            return None
        return self is not ScreenStatus.OFF

    @classmethod
    def from_label(cls, label: str) -> "ScreenStatus":
        """정답 CSV의 OFF / DESKTOP / CONTENT → ScreenStatus. 모름·빈 칸은 ValueError (채점에서 뺀다)."""
        try:
            return cls[label.strip().upper()]
        except KeyError:
            raise ValueError(f"알 수 없는 화면 라벨: {label!r}") from None
