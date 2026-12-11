"""Make checkout-only benchmark runners available after installed packages."""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[3]))
