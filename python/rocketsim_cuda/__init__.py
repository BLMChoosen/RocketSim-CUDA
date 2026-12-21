"""
RocketSim-CUDA: Ultra-parallel native C++/CUDA RocketSim physics engine with zero-copy PyTorch/DLPack tensors.
"""

import os
import sys

__version__ = "0.1.10"

if sys.platform == "win32":
    _cuda_candidates = [
        os.environ.get("CUDA_PATH", ""),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2",
    ]
    for _c in _cuda_candidates:
        if not _c:
            continue
        for _sub in (os.path.join("bin", "x64"), "bin"):
            _dir = os.path.join(_c, _sub)
            if os.path.isdir(_dir):
                try:
                    os.add_dll_directory(_dir)
                except OSError:
                    pass

from ._rocketsim_cuda import *  # noqa: F401, F403
from . import gym_env
from .gym_env import (
    RocketSimBatchedEnv,
    RocketSimEnv,
    GameEventTracker,
    BallPredTracker,
)

__all__ = [
    "__version__",
    "SimContext",
    "GpuTensorView",
    "GpuEvent",
    "Event",
    "RocketSimBatchedEnv",
    "RocketSimEnv",
    "GameEventTracker",
    "GameEventTrackerConfig",
    "BallPredTracker",
    "gym_env",
    "is_ball_probably_going_in",
    "zeros",
    "get_vram_info",
    "TICK_RATE",
    "DELTA_TIME",
]
