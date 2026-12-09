"""
FrameSource가 돌려주는 데이터 모양.

- Frame: 카메라 한 대의 이미지 한 장 + "언제, 어디서 찍었나"
- FrameBundle: 같은 시각에 찍은 한 강의실의 카메라 묶음

왜 한 장이 아니라 묶음인가?
- 기능 1(전원 퇴실)·기능 3(수업 외 이용)은 "강의실에 사람이 있나"를 묻는다.
  카메라 한 대만 보면 다른 카메라에 찍힌 사람을 놓치므로, 같은 시각의 모든 카메라를 함께 봐야 한다.

왜 missing(빠진 카메라)을 따로 알려 주나?
- 카메라가 빠진 묶음에서 사람이 안 보이면 "정말 아무도 없음"인지 "못 봤음"인지 구분할 수 없다.
- 그 판단(퇴실 확정을 미룰지, 남은 카메라로 인정할지)은 기능마다 다르므로,
  FrameSource는 빠진 사실만 정직하게 전달하고 판단은 각 기능에 맡긴다 (CLAUDE.md "FrameSource").
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SOURCE_SNAPSHOT = "snapshot"
SOURCE_RTSP = "rtsp"


class Frame:
    """카메라 한 대의 이미지 한 장.

    이미지는 image를 처음 읽을 때 파일에서 불러온다 (지연 로딩).
    촬영 간격·빠진 카메라 통계처럼 시각과 출처만 필요한 일에서
    수만 장을 디코딩하지 않기 위함이다. RTSP 프레임은 처음부터 이미지를 들고 있다.

    dataclass 대신 일반 클래스로 둔 이유: "처음 읽을 때 불러오기"를 property로 만들어야
    판정 코드가 지금처럼 frame.image만 쓰면 되기 때문이다.
    """

    def __init__(
        self,
        room: str,
        camera: str,
        captured_at: datetime,
        source: str,
        image: np.ndarray | None = None,
        path: Path | None = None,
    ):
        """
        room: 강의실 번호 (예: "301")
        camera: 논리 카메라 ID (예: "CCTV 1") — 설정 JSON의 name과 같다
        captured_at: 촬영 시각. 스냅샷은 파일 경로의 시각, RTSP는 받은 시각
        source: "snapshot" 또는 "rtsp"
        image: 이미 가진 이미지(BGR). 없으면 path에서 나중에 읽는다
        path: 스냅샷 파일 경로. RTSP는 None (비밀번호가 든 주소는 남기지 않는다)
        """
        if image is None and path is None:
            raise ValueError("image와 path 중 하나는 있어야 합니다")
        self.room = room
        self.camera = camera
        self.captured_at = captured_at
        self.source = source
        self.path = Path(path) if path is not None else None
        self._image = image

    @property
    def image(self) -> np.ndarray:
        """BGR 이미지. 스냅샷이면 처음 읽을 때 파일에서 불러와 기억해 둔다."""
        if self._image is None:
            image = cv2.imread(str(self.path))
            if image is None:
                raise OSError(f"이미지를 읽을 수 없습니다: {self.path}")
            self._image = image
        return self._image

    def __repr__(self) -> str:
        # 픽셀 값은 넣지 않는다. print(frame)에 수백만 개의 숫자가 쏟아지지 않게 하기 위함
        where = self.path if self.path is not None else self.source
        return f"Frame({self.room} {self.camera} {self.captured_at:%Y-%m-%d %H:%M:%S} {where})"


@dataclass(frozen=True)
class FrameBundle:
    """같은 시각에 찍은 한 강의실의 카메라 묶음."""

    room: str
    captured_at: datetime         # 묶음의 기준 시각 (판정 로직에 now로 넘기는 값)
    frames: dict[str, Frame]      # 카메라 ID → Frame. 받은 카메라만 들어 있다
    missing: list[str]            # 받아야 했지만 빠진 카메라 ID

    @property
    def is_complete(self) -> bool:
        """모든 카메라가 들어 있으면 True."""
        return not self.missing
