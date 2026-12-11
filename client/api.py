"""HTTP client for the inference server (stdlib only; keeps one connection alive)."""
import http.client, json
from urllib.parse import urlencode, urlparse


class ApiError(Exception):
    pass


class ServerDown(ApiError):
    """Cannot reach the server (refused, timeout, dropped connection) or it is not ready."""


class ServerNotReady(ServerDown):
    """HTTP 503: server is up but the model is still loading."""


class Dropped(ApiError):
    """HTTP 429: the server discarded this frame because a newer one was queued."""


class BadRequest(ApiError):
    """Other HTTP 4xx: our request was wrong (corrupt JPEG, too big, bad parameter)."""


class ServerError(ApiError):
    """HTTP 5xx or an unparsable reply."""


def _msg(data):
    try:
        return str(json.loads(data).get("error", data[:200]))
    except Exception:
        return data[:200].decode("utf-8", "replace")


class DetectorClient:
    def __init__(self, base_url="http://127.0.0.1:8000", timeout=2.0):
        u = urlparse(base_url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self._conn = None

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def _request(self, method, path, body=None, headers=None):
        for attempt in (0, 1):
            reused = self._conn is not None
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self._conn.request(method, path, body=body, headers=headers or {})
                resp = self._conn.getresponse()
                data = resp.read()
                break
            except (OSError, http.client.HTTPException) as e:
                self.close()
                if reused and attempt == 0:                                   # stale keep-alive connection: retry once, fresh
                    continue
                raise ServerDown(f"{type(e).__name__}: {e}") from e
        code = resp.status
        if code == 200:
            try:
                return json.loads(data)
            except ValueError as e:
                raise ServerError("server returned invalid JSON") from e
        if code == 429:
            raise Dropped(_msg(data))
        if code == 503:
            raise ServerNotReady(_msg(data))
        if 400 <= code < 500:
            raise BadRequest(f"HTTP {code}: {_msg(data)}")
        raise ServerError(f"HTTP {code}: {_msg(data)}")

    def health(self):
        return self._request("GET", "/health")

    def detect(self, jpeg_bytes, frame_id=None, box_conf=None, class_conf=None, nms_iou=None, check_class_id=None):
        params = {"frame_id": frame_id, "box_conf": box_conf, "class_conf": class_conf, "nms_iou": nms_iou,
                  "check_class_id": None if check_class_id is None else ("true" if check_class_id else "false")}
        q = urlencode({k: v for k, v in params.items() if v is not None})
        return self._request("POST", "/detect" + (f"?{q}" if q else ""), jpeg_bytes, {"Content-Type": "image/jpeg"})
