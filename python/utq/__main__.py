# SPDX-License-Identifier: Apache-2.0
"""Module entrypoint for `python3 -m utq`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
