"""Shared artifact naming, serialization, and explicit overwrite handling."""
import csv
import json
from pathlib import Path
import re
from datetime import datetime, timezone


def slug(value):
    result = re.sub(r'[^a-z0-9]+', '-', str(value).lower()).strip('-')
    if not result:
        raise ValueError(f'invalid artifact name component: {value!r}')
    return result


def artifact(root, stage, role, *parameters, ext='jsonl'):
    return Path(root) / ('_'.join([stage, role, *[slug(p) for p in parameters if p is not None]]) + '.' + ext)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def prepare_outputs(paths, *, resume=False, overwrite=False):
    if resume and overwrite:
        raise ValueError('--resume and --overwrite cannot be used together')
    existing = [Path(p) for p in paths if Path(p).exists()]
    if existing and not resume and not overwrite:
        raise FileExistsError(
            f'output already exists: {existing[0]}; use --resume, --overwrite, or another directory'
        )
    if overwrite:
        for path in existing:
            if not path.is_file():
                raise ValueError(f'only explicitly listed files may be overwritten: {path}')
            path.unlink()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def record_key(row):
    return row['case_id'], row['defense'], row['mode']
