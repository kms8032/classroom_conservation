"""
FrameSource: "이미지를 어디서 가져오는가"를 판정 코드에서 떼어 내는 약속(인터페이스).

왜 나누나?
- 개발(3050)에서는 외장 SSD의 스냅샷으로, 운영(5060)에서는 RTSP 영상으로 판정한다.
- 판정 코드가 "지금 입력이 스냅샷인지 RTSP인지" 알면, 같은 판정을 두 벌 짜야 하고
  스냅샷으로 측정한 정확도가 운영에서도 같다고 말할 수 없다.
- 그래서 판정 코드는 FrameSource.read()만 부르고, 무엇을 끼웠는지는 실행하는 쪽이 정한다.

    판정 코드 ──read()──▶ FrameSource ◀── SnapshotSource (개발·평가)
                                       ◀── RtspSource     (운영)

공장으로 치면 가공기는 "소재가 들어온다"만 알고, 소재가 창고에서 오는지 컨베이어에서 오는지는 모르는 것과 같다.
"""

from abc import ABC, abstractmethod

from .frame import FrameBundle


class FrameSource(ABC):
    """모든 FrameSource가 지켜야 하는 약속.

    with 문으로 쓰면 끝날 때 close()가 자동으로 불린다:

        with SnapshotSource(...) as source:
            while (bundle := source.read()) is not None:
                ...
    """

    def __init__(self, room: str, camera_names: list[str]):
        self.room = room
        # 이 강의실에서 받아야 하는 카메라 목록. 빠진 카메라(missing)를 계산하는 기준이다
        self.camera_names = list(camera_names)

    @abstractmethod
    def read(self) -> FrameBundle | None:
        """다음 묶음을 돌려준다. 더 줄 것이 없으면 None.

        - 스냅샷: 시각 순서대로 다음 묶음. 마지막 묶음 다음에는 None
        - RTSP: 지금 이 순간의 최신 묶음. None을 돌려주지 않는다
          (카메라가 전부 끊겨도 "전부 missing인 묶음"을 돌려준다)
        """

    def close(self) -> None:
        """붙잡고 있는 자원(카메라 연결 등)을 정리한다. 정리할 것이 없으면 아무것도 안 한다."""

    def _missing(self, received: dict) -> list[str]:
        """받아야 할 카메라 중 received에 없는 카메라 이름. (두 Source가 같은 규칙을 쓰게 한 곳에 둔다)"""
        return [name for name in self.camera_names if name not in received]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
