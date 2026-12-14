"""Extract the main text as a reading copy; the full main.pdf is the submission."""
from pathlib import Path
import re
import sys
import fitz

aux, source, target = sys.argv[1:]
match = re.search(r'\\newlabel\{page:main-last\}\{\{[^}]*\}\{(\d+)\}', Path(aux).read_text())
if not match:
    raise SystemExit('No main-text boundary found.')
with fitz.open(source) as full, fitz.open() as body:
    body.insert_pdf(full, from_page=0, to_page=int(match.group(1)) - 1)
    body.save(target)
print(f'Wrote {target}: {match.group(1)} main-text pages (reading copy only).')
