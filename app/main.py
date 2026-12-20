"""Build a complete exam without human involvement.

    python -m app.main configs/demo_exam.json
"""

import argparse
import sys
from pathlib import Path

from app.exam.models import ExamConfig
from app.exam.pipeline import ExamBuilder


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Autonomous, verified exam builder")
    parser.add_argument("config", type=Path, help="exam configuration (JSON)")
    parser.add_argument("--out", type=Path, default=Path("data/exams"))
    args = parser.parse_args()

    config = ExamConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    builder = ExamBuilder(config, root=args.out)
    try:
        issued = builder.run()
    except (ConnectionError, ValueError) as exc:
        print(f"STOPPED: {exc}")
        return 2
    if issued:
        print(f"EXAM ISSUED: {builder.folder / 'paper.html'}")
        return 0
    print("NO PAPER ISSUED: some questions could not be verified. "
          f"Rerun to continue. See {builder.folder / 'report.json'}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
