"""Export the issue IDs used as model-pattern mining inputs.

Example:
    python artifact/build_historical_issue_ids.py \
        --pytorch-root /path/to/issues-with-labels \
        --tensorflow-root /path/to/tf-issue-with-labels \
        --output artifact/historical_issue_ids.csv
"""

import argparse
import csv
import re
from pathlib import Path


ISSUE_NAME = re.compile(r"issue_([1-9][0-9]*)\.py\Z")
FRAMEWORKS = {
    "pytorch": "https://github.com/pytorch/pytorch/issues/",
    "tensorflow": "https://github.com/tensorflow/tensorflow/issues/",
}
EXPECTED = {"pytorch": 10214, "tensorflow": 2717}


def collect(root: Path, framework: str) -> list[tuple[str, int, str, str]]:
    rows = []
    seen = set()
    for category in ("crash", "inconsistency"):
        directory = root / category
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.iterdir():
            match = ISSUE_NAME.fullmatch(path.name)
            if match is None or not path.is_file():
                continue
            issue_id = int(match.group(1))
            if issue_id in seen:
                raise ValueError(f"Duplicate {framework} issue ID: {issue_id}")
            seen.add(issue_id)
            rows.append(
                (framework, issue_id, category, FRAMEWORKS[framework] + str(issue_id))
            )
    rows.sort(key=lambda row: row[1])
    if len(rows) != EXPECTED[framework]:
        raise ValueError(
            f"Expected {EXPECTED[framework]} {framework} IDs, found {len(rows)}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytorch-root", type=Path, required=True)
    parser.add_argument("--tensorflow-root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifact/historical_issue_ids.csv")
    )
    args = parser.parse_args()
    rows = collect(args.pytorch_root, "pytorch") + collect(
        args.tensorflow_root, "tensorflow"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("framework", "issue_id", "category", "issue_url"))
        writer.writerows(rows)
    for framework in FRAMEWORKS:
        print(f"{framework}: {sum(row[0] == framework for row in rows)} IDs")
    print(args.output)


if __name__ == "__main__":
    main()
