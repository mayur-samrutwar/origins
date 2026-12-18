"""Check SHA-256 integrity of the released files using only Python's standard library."""
from pathlib import Path
from hashlib import sha256
import sys

root=Path(__file__).resolve().parent
manifest=root/'SHA256SUMS'
errors=[]
files=manifest.read_text().splitlines()
for line in files:
    digest,rel=line.split('  ',1)
    path=root/rel
    if not path.is_file() or sha256(path.read_bytes()).hexdigest()!=digest:
        errors.append(rel)
if errors:
    print('Changed or missing files:',*errors,sep='\n')
    sys.exit(1)
print('All',len(files),'listed files match SHA-256.')
