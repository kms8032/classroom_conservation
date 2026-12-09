"""
RTSP 영상에서 지금 이 순간의 카메라 묶음을 돌려준다.

새로 연결 코드를 짜지 않고, 이미 만든 stream/의 CameraManager(카메라별 스레드, 최신 프레임 유지)를 감싼다.
RtspSource가 하는 일은 CameraManager의 결과를 FrameBundle 모양으로 바꾸는 것뿐이다.

스냅샷과 다른 점:
- read()는 "다음" 묶음이 아니라 "지금" 묶음을 돌려준다. 같은 프레임이 두 번 나올 수도 있다
  (판정 루프가 카메라 FPS보다 자주 부르면). 판정 쪽은 captured_at으로 구분할 수 있다.
- 오래된 프레임(max_age_sec 초과)은 받지 않은 것으로 본다. 카메라가 멈췄는데
  마지막 화면으로 계속 판단하는 것을 막기 위함이다 (CameraManager와 같은 규칙).

운영(5060)에서 지킬 것 (구현은 stream/에 있다):
- RTSP는 TCP로 고정한다. UDP는 패킷 손실로 화면이 깨진 채 들어와 판정을 흐린다
  (stream/rtsp_reader.py가 import cv2 전에 OPENCV_FFMPEG_CAPTURE_OPTIONS를 넣는다).
- 카메라별 스레드가 최신 프레임 하나만 유지한다. 판정이 느려도 밀린 프레임이 쌓이지 않게 하기 위함이다.
- 촬영 시각은 "받은 시각"이다. 카메라 내부 시계는 장비마다 어긋날 수 있어 믿지 않는다.
- 프레임 이름은 classroom_<room>.json의 name을 쓴다. 301호는 IP 재부여 뒤 .env의 IP 번호와
  좌석 ROI(10월 번호)가 어긋났을 수 있다 → TODO: config/cameras.json의 현재 구간과 맞춰 확인
"""

from datetime import datetime

from stream.camera_info import CameraInfo
from stream.camera_manager import MAX_FRAME_AGE_SEC, CameraManager

from .frame import SOURCE_RTSP, Frame, FrameBundle
from .source import FrameSource


class RtspSource(FrameSource):
    """CameraManager를 감싼 FrameSource."""

    def __init__(
        self,
        room: str,
        cameras: list[CameraInfo] | None = None,
        manager=None,
        camera_names: list[str] | None = None,
        max_age_sec: float = MAX_FRAME_AGE_SEC,
    ):
        """
        보통은 cameras(load_cameras 결과)만 넣는다.

        manager, camera_names는 테스트용 입구다: 진짜 카메라 대신 가짜 manager를 넣어
        카메라 없이도 FrameBundle 변환이 맞는지 시험할 수 있게 한다.
        """
        if manager is None:
            if cameras is None:
                raise ValueError("cameras 또는 manager 중 하나는 있어야 합니다")
            manager = CameraManager(cameras)
            camera_names = [cam.name for cam in cameras]
        elif camera_names is None:
            raise ValueError("manager를 직접 넣을 때는 camera_names도 함께 넣어야 합니다")

        super().__init__(room, camera_names)
        self._manager = manager
        self._max_age_sec = max_age_sec
        self._started = False

    def start(self) -> None:
        """카메라 연결 스레드를 시작한다. read() 전에 한 번 부른다 (with 문을 쓰면 자동)."""
        if not self._started:
            self._manager.start_all()
            self._started = True

    def read(self) -> FrameBundle | None:
        now = datetime.now()
        latest = self._manager.get_latest_with_time(self._max_age_sec)

        frames = {
            camera: Frame(
                room=self.room,
                camera=camera,
                captured_at=datetime.fromtimestamp(frame_time),
                source=SOURCE_RTSP,
                image=image,
            )
            for camera, (image, frame_time) in latest.items()
        }
        # 카메라가 전부 끊겨도 None이 아니라 "전부 missing인 묶음"을 돌려준다.
        # 운영 루프가 멈추지 않고, 판정 쪽이 "카메라 전부 끊김"을 알 수 있게 하기 위함이다.
        return FrameBundle(
            room=self.room,
            captured_at=now,
            frames=frames,
            missing=self._missing(frames),
        )

    def close(self) -> None:
        if self._started:
            self._manager.stop_all()
            self._started = False

    def __enter__(self):
        self.start()
        return self
