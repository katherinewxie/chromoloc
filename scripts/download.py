"""Download public inputs and verify their checksums.

    python scripts/download.py cortex|cerebellum|colocalization [data/raw]

Files already present are kept.
"""
import gzip
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with urllib.request.urlopen(url) as r, open(part, 'wb') as f:
        shutil.copyfileobj(r, f, 2**22)
    part.rename(path)


def transcripts(path, archive):
    """The Xenium sections are distributed compressed or inside a larger archive."""
    if archive.name.endswith('.tar.gz'):
        with tarfile.open(archive, 'r|gz') as t:
            for m in t:
                if m.isfile() and m.name.rsplit('/', 1)[-1] == 'transcripts.parquet':
                    with open(path, 'wb') as f:
                        shutil.copyfileobj(t.extractfile(m), f, 2**22)
                    return
        raise ValueError('No transcripts in ' + archive.name)
    with gzip.open(archive) as r, open(path, 'wb') as f:
        shutil.copyfileobj(r, f, 2**22)


def public(study, raw):
    for s in pd.read_csv(ROOT/'data'/f'{study}_sources.tsv', sep='\t').itertuples():
        path = raw/study/s.name
        if not path.exists():
            print('downloading', s.name, flush=True)
            if s.name.startswith('GSM'):
                archive = raw/study/s.url.rsplit('/', 1)[-1]
                fetch(s.url, archive); transcripts(path, archive); archive.unlink()
            else:
                fetch(s.url, path)
        print(s.name, 'ok' if digest(path) == s.sha256 else 'CHECKSUM DIFFERS', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('cortex', 'cerebellum', 'colocalization'):
        public(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else ROOT/'data/raw'))
    else:
        sys.exit(__doc__)
