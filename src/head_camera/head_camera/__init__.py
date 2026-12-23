"""头部相机 HTTP 客户端，复用服务已打开的设备。"""

import time

import numpy as np
import requests


class HeadCamera:
    def __init__(self, camera: str, *, base_url: str = 'http://127.0.0.1:8310',
                 stale_timeout_s: float = 5.0) -> None:
        self.camera = camera
        self._base = base_url.rstrip('/')
        self._session = requests.Session()
        self._stale_timeout = stale_timeout_s
        self._last: tuple[float, bytes] | None = None
        self._closed = False
        self.width = self.height = 0

    def _get(self, path: str, timeout: float, fresh: bool = False) -> requests.Response:
        if self._closed:
            raise RuntimeError('HeadCamera 已关闭')
        params = {'camera': self.camera}
        if fresh:
            params['fresh'] = '1'
        try:
            response = self._session.get(self._base + path, params=params, timeout=timeout)
        except requests.Timeout as exc:
            raise TimeoutError(f'等待头部相机 {self.camera} 超时') from exc
        if response.status_code == 504:
            raise TimeoutError(f'等待头部相机 {self.camera} 新帧超时')
        response.raise_for_status()
        return response

    def grab_jpeg(self, timeout: float = 5.0, *, fresh: bool = True) -> bytes:
        response = self._get('/frame/color.jpg', timeout, fresh)
        age = float(response.headers.get('X-Frame-Age-Ms', 0)) / 1000
        self._last = time.monotonic() - age, response.content
        return response.content

    def _decode(self, jpeg: bytes) -> np.ndarray:
        import cv2
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
        if image is None:
            raise RuntimeError(f'头部相机 {self.camera} JPEG 解码失败')
        self.height, self.width = image.shape[:2]
        return image

    def grab(self, timeout: float = 5.0, *, fresh: bool = True) -> np.ndarray:
        return self._decode(self.grab_jpeg(timeout, fresh=fresh))

    def latest(self) -> np.ndarray | None:
        last = self._last
        if last is None or time.monotonic() - last[0] > self._stale_timeout:
            return None
        return self._decode(last[1])

    def intrinsics(self, timeout: float = 2.0) -> dict | None:
        info = self._get('/api/intrinsic', timeout).json()
        return info if info['available'] else None

    def close(self) -> None:
        self._closed = True
        self._last = None
        self._session.close()

    def __enter__(self) -> 'HeadCamera':
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
