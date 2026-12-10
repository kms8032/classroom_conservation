"""
알림을 어디로 내보낼지. 운영 루프는 AlertSink.send만 부른다.

- RecordOnlySink: 그림자 운영. 화면에 찍기만 하고 보내지 않는다 (sent=False로 기록됨)
- SlackSink: feat/slack에서 봇 토큰이 생기면 같은 모양으로 추가한다

왜 나누나: 같은 운영 루프를 "보내지 않고 기록만" / "슬랙으로 보냄"으로 바꿔 끼우기 위함 (FrameSource와 같은 생각).
"""

from typing import Protocol

from presence.alerts import Alert


class AlertSink(Protocol):
    def send(self, alert: Alert) -> bool:
        """보냈으면 True. 기록(sent 칸)에 그대로 남는다."""
        ...


class RecordOnlySink:
    def send(self, alert: Alert) -> bool:
        print(f"[알림·보내지 않음] {alert.at:%m-%d %H:%M:%S} {alert.kind.value}: {alert.message}", flush=True)
        return False
