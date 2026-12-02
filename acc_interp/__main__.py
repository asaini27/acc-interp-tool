import sys

if sys.version_info < (3, 9):
    sys.exit(f"acc-interp needs Python 3.9 or newer; this is {sys.version.split()[0]} ({sys.executable}). "
             "Activate the environment you installed it in first.")

from .cli import main

main()
