# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Attribution of a warning to the first frame outside divi."""

import os
import sys
from pathlib import Path

_DIVI_PREFIX = os.path.join(Path(__file__).parent, "")


def find_outside_divi_stacklevel() -> int:
    """Return the ``stacklevel`` attributing the caller's warning to the first
    frame outside divi."""
    frame = sys._getframe(1)
    stacklevel = 1
    while frame is not None and frame.f_code.co_filename.startswith(_DIVI_PREFIX):
        frame = frame.f_back
        stacklevel += 1
    return stacklevel
