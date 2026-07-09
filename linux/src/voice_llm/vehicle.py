from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import time
from typing import Any
from urllib.parse import urlparse


SUPPORTED_MODES = {"PARK", "DRIVE", "REVERSE"}
SUPPORTED_MEDIA = {"music", "video"}
SUPPORTED_MEDIA_ACTIONS = {"play", "pause", "toggle", "next", "prev", "set_volume"}


class VehicleError(RuntimeError):
    pass


def parse_vehicle_state(payload: bytes) -> dict[str, Any] | None:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return None

    try:
        data = json.loads(text)
    except ValueError:
        return None

    if not isinstance(data, dict) or "mode" not in data:
        return None
    return data


class VehicleClient:
    def __init__(
        self,
        url: str = "ws://127.0.0.1:8080",
        timeout: float = 1.0,
        sock=None,
        max_text_frame_bytes: int = 16384,
        max_frame_bytes: int = 1048576,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.sock = sock
        self.max_text_frame_bytes = max_text_frame_bytes
        self.max_frame_bytes = max_frame_bytes
        self._state: dict[str, Any] | None = None

    def connect(self) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme != "ws":
            raise VehicleError(f"unsupported vehicle websocket url: {self.url}")

        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        sock = socket.create_connection((host, port), timeout=self.timeout)
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        sock.sendall(request.encode("ascii"))
        response = sock.recv(4096)
        if b" 101 " not in response.split(b"\r\n", 1)[0]:
            sock.close()
            raise VehicleError("vehicle websocket handshake failed")

        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        )
        if expected not in response:
            sock.close()
            raise VehicleError("vehicle websocket accept key mismatch")

        sock.settimeout(0.05)
        self.sock = sock
        self.subscribe_state_only()
        time.sleep(0.05)

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def latest_state(self) -> dict[str, Any] | None:
        self.poll()
        return self._state

    def poll(self) -> None:
        if self.sock is None:
            return
        while True:
            try:
                opcode, payload = self._recv_frame()
            except TimeoutError:
                return
            except (OSError, OverflowError, VehicleError):
                return
            if opcode == 0x1:
                state = parse_vehicle_state(payload)
                if state is not None:
                    self._state = state

    def subscribe_state_only(self) -> None:
        self._send_text(json.dumps({"cmd": "subscribe", "streams": ["state"]}, separators=(",", ":")))

    def set_mode(self, mode: str) -> None:
        mode = mode.upper()
        if mode not in SUPPORTED_MODES:
            raise VehicleError(f"unsupported mode: {mode}")
        self._send_text(json.dumps({"cmd": "set_mode", "value": mode}, separators=(",", ":")))

    def control_media(self, media: str, action: str, value: int | None = None) -> None:
        media = media.lower()
        action = action.lower()
        if media not in SUPPORTED_MEDIA or action not in SUPPORTED_MEDIA_ACTIONS:
            raise VehicleError(f"unsupported media command: {media}.{action}")
        if media == "video" and action == "set_volume":
            media = "music"
        command_action = "volume" if action == "set_volume" else action
        payload: dict[str, Any] = {"cmd": f"{media}_{command_action}"}
        if action == "set_volume":
            if value is None:
                raise VehicleError("media volume command requires value")
            payload["value"] = max(0, min(100, int(value)))
        self._send_text(json.dumps(payload, separators=(",", ":")))

    def set_navigation_destination(
        self,
        lat: float,
        lon: float,
        name: str = "",
        address: str = "",
        poi_id: str = "",
    ) -> None:
        if abs(lat) > 90.0 or abs(lon) > 180.0:
            raise VehicleError(f"invalid navigation destination: {lat},{lon}")
        payload = {
            "cmd": "set_navigation_destination",
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "name": name,
            "address": address,
            "poi_id": poi_id,
        }
        self._send_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        self._wait_for_ack("nav_destination_set", timeout=min(1.5, max(0.2, self.timeout)))

    def _send_text(self, text: str) -> None:
        if self.sock is None:
            raise VehicleError("vehicle websocket is not connected")
        data = text.encode("utf-8")
        if len(data) > 65535:
            raise VehicleError("vehicle command is too large")
        mask = os.urandom(4)
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(data))
        if len(data) < 126:
            header = bytes([0x81, 0x80 | len(data)])
        else:
            header = bytes([0x81, 0x80 | 126]) + len(data).to_bytes(2, "big")
        self.sock.sendall(header + mask + masked)

    def _wait_for_ack(self, key: str, timeout: float = 1.0) -> None:
        if self.sock is None:
            raise VehicleError("vehicle websocket is not connected")

        deadline = time.monotonic() + timeout
        previous_timeout = self.sock.gettimeout()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VehicleError(f"vehicle command ack timed out: {key}")
                self.sock.settimeout(min(0.1, remaining))
                try:
                    opcode, payload = self._recv_frame()
                except TimeoutError:
                    continue

                if opcode != 0x1:
                    continue
                state = parse_vehicle_state(payload)
                if state is not None:
                    self._state = state
                    continue
                try:
                    data = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if isinstance(data, dict) and data.get(key) is True:
                    return
        finally:
            self.sock.settimeout(previous_timeout)

    def _recv_frame(self) -> tuple[int, bytes]:
        header = self._recv_exact(2)
        opcode = header[0] & 0x0F
        length = header[1] & 0x7F
        if length == 126:
            length = int.from_bytes(self._recv_exact(2), "big")
        elif length == 127:
            length = int.from_bytes(self._recv_exact(8), "big")
        if length > self.max_frame_bytes:
            raise VehicleError(f"vehicle websocket frame is too large: {length}")
        if opcode == 0x1 and length > self.max_text_frame_bytes:
            raise VehicleError(f"vehicle text frame is too large: {length}")
        payload = self._recv_exact(length)
        return opcode, payload

    def _recv_exact(self, length: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < length:
            try:
                chunk = self.sock.recv(length - len(chunks))
            except socket.timeout as exc:
                raise TimeoutError from exc
            if not chunk:
                raise OSError("vehicle websocket closed")
            chunks.extend(chunk)
        return bytes(chunks)
