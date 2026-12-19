"""Read-only validation of a manually labeled test CSV."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import TEST, audit, digest
from src.schema import read_csv


def check(path):
    audit(read_csv(path), labeled=True)
    print("SHA-256", digest(path))


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else TEST)
