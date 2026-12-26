"""Find the AMD GPU, and say what is missing when it can't be used.

Stands alone: it imports nothing else of this service.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from pathlib import Path
from typing import List, Optional

_KFD = Path("/dev/kfd")
# AMD's packages hold the code for one type of GPU each: rocm-sdk-device-gfx1201.
_DEVICE_PACKAGE = "rocm-sdk-device-"
_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def installed() -> bool:
    """Whether MIGraphX, which runs models on it, is installed (Dockerfile.amd)."""
    return importlib.util.find_spec("migraphx") is not None


def gpus() -> List[str]:
    """The type ("gfx1201") of each AMD GPU the kernel lists, in its order."""
    found = []
    for node in sorted(_KFD_NODES.glob("*/properties"), key=lambda path: int(path.parent.name)):
        try:
            properties = dict(line.split(maxsplit=1) for line in node.read_text().splitlines())
            version = int(properties["gfx_target_version"])  # 120001; 0 for a CPU
        except (OSError, KeyError, ValueError):
            continue  # not one this container was given
        if version:
            found.append(f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}")
    return found


def supported() -> List[str]:
    """The types of GPU that the installed ROCm has code for."""
    names = (dist.name.lower().replace("_", "-") for dist in importlib.metadata.distributions())
    return sorted({name.removeprefix(_DEVICE_PACKAGE) for name in names if name.startswith(_DEVICE_PACKAGE)})


def default() -> int:
    """The number of the first GPU of a type we have code for, or 0. A processor's
    built-in GPU is listed too, and may come before the card."""
    types = supported()
    return next((number for number, gpu in enumerate(gpus()) if gpu in types), 0)


def problem(device: int = 0) -> Optional[str]:
    """What stops us from using GPU number `device`, or None."""
    listed = gpus()
    if not listed:
        return "the kernel lists no AMD GPU (is the host's amdgpu driver loaded?)"
    if device >= len(listed):
        return f"GPU {device} was asked for, but the kernel lists {len(listed)}, counted from 0: {listed}"
    if listed[device] not in (types := supported()):
        return f"GPU {device} is {listed[device]}, but this install is built for {types}; the kernel lists {listed}"
    if not _KFD.exists():
        return f"{_KFD} is missing (docker run needs --device /dev/kfd --device /dev/dri)"
    if not os.access(_KFD, os.R_OK | os.W_OK):
        return f"this user may not open {_KFD} (docker run needs --group-add with the group that owns it)"
    return None
