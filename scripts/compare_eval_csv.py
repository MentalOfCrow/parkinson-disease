"""Compare scores from two saved evaluator CSVs without running the simulator."""

import argparse
import csv
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

KEY_FIELDS = ("policy", "task_id", "patient_profile_id", "seed")
Key = tuple[str, str, str, int]


def read_scores(path: Path) -> dict[Key, Decimal]:
    scores: dict[Key, Decimal] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        header = rows.fieldnames or []
        for field in (*KEY_FIELDS, "score"):
            if header.count(field) != 1:
                raise ValueError(f"{path}: expected exactly one {field!r} column")

        for row in rows:
            where = f"{path}:{rows.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{where}: row length does not match header")
            if any(not row[field].strip() for field in KEY_FIELDS):
                raise ValueError(f"{where}: empty episode key field")
            try:
                seed = int(row["seed"])
            except ValueError as exc:
                raise ValueError(f"{where}: invalid seed {row['seed']!r}") from exc
            key = (row["policy"], row["task_id"], row["patient_profile_id"], seed)
            if key in scores:
                raise ValueError(f"{where}: duplicate episode key {key!r}")
            try:
                score = Decimal(row["score"])
            except InvalidOperation as exc:
                raise ValueError(f"{where}: invalid score {row['score']!r}") from exc
            if not score.is_finite():
                raise ValueError(f"{where}: non-finite score {score}")
            scores[key] = score
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        before = read_scores(args.before)
        after = read_scores(args.after)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((*KEY_FIELDS, "status", "score_after_minus_before"))
    for key in sorted(before.keys() | after.keys()):
        if key not in after:
            writer.writerow((*key, "before_only", ""))
        elif key not in before:
            writer.writerow((*key, "after_only", ""))
        else:
            writer.writerow((*key, "matched", after[key] - before[key]))


if __name__ == "__main__":
    main()
