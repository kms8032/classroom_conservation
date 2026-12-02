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

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass(frozen=True)
class Frame:
    """카메라 한 대의 이미지 한 장."""

    room: str              # 강의실 번호 (예: "301")
    camera: str            # 카메라 이름 (예: "CCTV 1") — 설정 JSON의 name과 같다
    captured_at: datetime  # 촬영 시각. 스냅샷은 파일 경로의 시각, RTSP는 받은 시각
    source: str            # 출처. 스냅샷은 파일 경로, RTSP는 "rtsp" (비밀번호가 든 주소는 넣지 않는다)
    # repr=False: print(frame)을 했을 때 수백만 개의 픽셀 값이 쏟아지지 않게 하기 위함
    image: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class FrameBundle:
    """같은 시각에 찍은 한 강의실의 카메라 묶음."""

    room: str
    captured_at: datetime         # 묶음의 기준 시각 (판정 로직에 now로 넘기는 값)
    frames: dict[str, Frame]      # 카메라 이름 → Frame. 받은 카메라만 들어 있다
    missing: list[str]            # 받아야 했지만 빠진 카메라 이름

    @property
    def is_complete(self) -> bool:
        """모든 카메라가 들어 있으면 True."""
        return not self.missing
