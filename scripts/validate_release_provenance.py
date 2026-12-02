"""Check the evidence inventory and enforce publication requirements."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "local_file", "upstream_repository", "upstream_revision", "original_file",
    "copyright_holder", "licence", "modification_status", "redistribution_status", "evidence",
)
RESOLVED = {"APPROVED", "NOTICE_PRESENT", "EXTERNAL"}
OPEN = {"REVIEW", "BLOCKED"}


def validate(root, *, release=False):
    """Return inventory errors and, for stable publication, unresolved decisions."""
    with (root / "reports/LICENSE_AUDIT.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            return ["Invalid provenance inventory columns"]
        rows = list(reader)
    errors = []
    identities = set()
    for row in rows:
        local = row["local_file"]
        source = row["upstream_repository"]
        status = row["redistribution_status"]
        if None in row or not all(row.values()) or status not in RESOLVED | OPEN:
            errors.append("Incomplete provenance record: " + local)
        if (local, source) in identities:
            errors.append("Duplicate provenance record: {} ({})".format(local, source))
        identities.add((local, source))
        path = (root / local).resolve()
        if (path != root and root not in path.parents) or not path.exists():
            errors.append("Unresolved local path: " + local)
        if status == "NOTICE_PRESENT":
            notices = list((root / "third_party/licenses").glob("*.txt"))
            if not any(notice.relative_to(root).as_posix() in row["evidence"] and notice.stat().st_size
                       for notice in notices):
                errors.append("Missing cited notice: " + local)
        if release and status in OPEN:
            errors.append("{}: {} ({})".format(status, local, source))
    if not any(row["local_file"] == "." for row in rows):
        errors.append("Missing first-party project provenance record")
    if release:
        licence = root / "LICENSE"
        if not licence.is_file() or not licence.stat().st_size:
            errors.append("Missing author-approved project LICENSE")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Reject unresolved stable publication requirements")
    args = parser.parse_args()
    errors = validate(ROOT, release=args.release)
    for error in errors:
        print(error, file=sys.stderr)
    print("Provenance inventory {}.".format("has blockers" if errors else "passed"))
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
