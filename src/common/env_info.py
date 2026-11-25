"""Write results/env.json: Python, platform, pinned package versions, MPS, date."""
import argparse
import json
import platform
import re
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pinned_packages(req_file: Path) -> list[str]:
    """Package names listed in requirements.txt (comments and blanks skipped)."""
    names = []
    for line in req_file.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.append(re.split(r"[=<>!~\[ ]", line)[0])
    return names


EXTRAS = ["pytensor", "xarray", "pymc-extras", "arviz-base", "arviz-stats", "arviz-plots",
          "pytensor-distributions", "xarray-einstats"]


def installed_versions(names: list[str]) -> dict:
    """Versions of the given packages that are installed (missing ones skipped)."""
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            pass
    return out


def collect() -> dict:
    """Gather environment facts."""
    try:
        import torch
    except ImportError:
        torch = None
    mps = getattr(getattr(getattr(torch, "backends", None), "mps", None), "is_available", lambda: False)()

    return {
        "date": date.today().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_mps_available": bool(mps),
        "packages": {n: installed_versions([n]).get(n, "NOT INSTALLED") for n in pinned_packages(ROOT / "requirements.txt")},
        "extra_packages": installed_versions(EXTRAS),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results" / "env.json"))
    args = parser.parse_args()
    info = collect()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
