"""Parse-only check for a generated sd-scripts command line.

Run with the LunarTrain venv python, from inside ``sd-scripts``:

    python tests/_parse_check.py <script.py> <arg> <arg> ...

Imports the real training script, builds its real parser and runs exactly the
argument handling its ``__main__`` block does -- ``parse_args``,
``verify_command_line_training_args`` and ``read_config_from_file`` -- then
stops. Training never starts; no model weights are loaded.

Exits 0 and prints ``PARSE_OK`` on success.
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

# This file lives in tests/, so sys.path[0] is tests/ -- the training scripts
# are top-level modules of the sd-scripts folder we were launched from.
sys.path.insert(0, os.getcwd())

from library import args as args_util  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: _parse_check.py <script.py> [args...]", file=sys.stderr)
        return 2
    script, rest = argv[1], argv[2:]
    module_name = script[:-3] if script.endswith(".py") else script

    # read_config_from_file() re-runs parse_args() against sys.argv, so sys.argv
    # must look exactly like a real invocation of the training script.
    sys.argv = [script, *rest]

    mod = importlib.import_module(module_name)
    parser = mod.setup_parser()
    args = parser.parse_args()
    args_util.verify_command_line_training_args(args)
    args = args_util.read_config_from_file(args, parser)

    print(f"PARSE_OK {module_name}")
    print(f"output_dir={getattr(args, 'output_dir', None)}")
    print(f"dataset_config={getattr(args, 'dataset_config', None)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
