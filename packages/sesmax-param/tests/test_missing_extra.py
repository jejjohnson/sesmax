"""Importing ``sesmax_param.da`` without vardax names the extra that brings it.

``import sesmax_param`` itself must not need vardax.
"""

from __future__ import annotations

import subprocess
import sys


def test_import_without_vardax_names_the_extra():
    code = (
        "import sys\n"
        "sys.modules['vardax'] = None\n"
        "import sesmax_param\n"
        "try:\n"
        "    import sesmax_param.da\n"
        "except ImportError as err:\n"
        "    print(err)\n"
        "else:\n"
        "    raise SystemExit('imported without the extra')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "sesmax-core[da]" in result.stdout, result.stdout
