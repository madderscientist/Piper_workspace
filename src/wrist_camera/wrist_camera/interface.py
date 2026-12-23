"""腕部取图和标定所需的最小驱动接口。"""

from typing import Protocol

import numpy as np


class Camera(Protocol):
    width: int
    height: int

    def grab(self, timeout: float = 5.0, *, fresh: bool = True) -> np.ndarray: ...

    def latest(self) -> np.ndarray | None: ...

    def close(self) -> None: ...
