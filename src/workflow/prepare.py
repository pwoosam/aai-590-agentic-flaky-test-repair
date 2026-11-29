"""Build an original-only metadata manifest and download explicitly selected ZIPs."""

import argparse
import json
from pathlib import Path

import reproflake_data as data

from .cases import load_cases
from .experiment import fingerprint

FIELDS = [
    "case_id",
    "archive_id",
    "project",
    "split",
    "module",
    "test_name",
    "category",
    "java_version",
    "nondex_seed",
    "polluter",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/reproflake"))
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--case", action="append")
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    if args.split == "test" and (not args.frozen or args.case):
        parser.error("Held-out downloads require the frozen cohort")
    client = data.session()
    metadata = args.data / "metadata"
    output = args.data / "workflow_cases.csv"
    if not output.is_file():
        data.acquire_metadata(client, metadata)
        frame = data.project_split(data.load_metadata(metadata)[0])
        frame[FIELDS].to_csv(output, index=False)
    if args.split is None:
        print(output)
        return
    rows = load_cases(output)
    chosen = [row for row in rows if row["split"] == args.split]
    ids = {row["case_id"] for row in chosen}
    if args.frozen:
        manifest = json.loads(args.frozen.read_text(encoding="utf-8"))
        if manifest["case_manifest"] != fingerprint(rows):
            parser.error("Case manifest differs from the freeze")
        requested = set(manifest["case_ids"])
    else:
        requested = set(args.case) if args.case else ids
    if not requested or not requested <= ids:
        parser.error("Requested case IDs do not belong to the requested split")
    archives = {row["archive_id"] for row in chosen if row["case_id"] in requested}
    catalog = data.archive_catalog(metadata).set_index("archive_id", drop=False)
    for archive_id in sorted(archives):
        record = data.download_archive(
            client, catalog.loc[archive_id].to_dict(), args.data / "archives"
        )
        print(record["local_path"], flush=True)


if __name__ == "__main__":
    main()
