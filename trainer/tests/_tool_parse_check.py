"""Parse-only check for a generated sd-scripts tool command line.

Run with the LunarTrain venv python, from inside ``sd-scripts``:

    python tests/_tool_parse_check.py <networks/thing.py> <arg> <arg> ...

Imports the real tool script, builds its real parser and calls
``parse_args``, then stops. The tool's own work never starts, so no model
weights are read and nothing is written.

Exits 0 and prints ``PARSE_OK`` on success.
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

# The sd-scripts folder we were launched from, for ``library.*``.
sys.path.insert(0, os.getcwd())


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: _tool_parse_check.py <script.py> [args...]", file=sys.stderr)
        return 2
    script, rest = argv[1], argv[2:]
    stem = script[:-3] if script.endswith(".py") else script

    # Python puts a script's own folder on sys.path[0], which is how
    # networks/sdxl_merge_lora.py resolves `import lora`. Reproduce that, or
    # the import fails here for a reason the real command would never hit.
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    module_name = os.path.basename(stem)

    sys.argv = [script, *rest]
    mod = importlib.import_module(module_name)
    parser = mod.setup_parser()
    args = parser.parse_args()

    print(f"PARSE_OK {module_name}")
    for key in ("save_to", "dst_path", "train_data_dir", "model_dir"):
        if hasattr(args, key):
            print(f"{key}={getattr(args, key)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
