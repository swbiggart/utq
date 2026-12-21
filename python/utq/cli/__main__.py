# SPDX-License-Identifier: Apache-2.0
"""Allow `python3 -m utq.cli ...` invocation identically to `python3 -m utq ...`."""
from __future__ import annotations

from . import main

if __name__ == "__main__":
    raise SystemExit(main())
