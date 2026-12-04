"""Where things live, on the laptop and inside the Modal image (which mirrors the laptop layout under /root/Physic_Solver).

Importing this module makes the shared benchmark code importable (`import d360`, `import metrics`); it is worker 1's code
and is never copied or edited. Two environment variables move the data and the cache onto the Modal volume:

    D360_DATA     folder that holds <object>/episode_<k>/...   (default: deform360/data/processed)
    WS360_CACHE   packed points and densifying weights          (default: routes/3dws/cache)
"""
import os
import sys
from pathlib import Path

ROUTE = Path(__file__).resolve().parents[1]
VENDOR = ROUTE / "vendor" / "3d-world-simulator"
D360_SCRIPTS = ROUTE.parents[1] / "deform360" / "scripts"
CACHE = Path(os.environ.get("WS360_CACHE", ROUTE / "cache"))

for p in (D360_SCRIPTS, VENDOR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import d360  # noqa: E402

if "D360_DATA" in os.environ:
    d360.DATA = Path(os.environ["D360_DATA"])
