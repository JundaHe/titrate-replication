"""Check the compiled main-text limit and unresolved LaTeX diagnostics."""
from pathlib import Path
import argparse
import re

parser = argparse.ArgumentParser()
parser.add_argument('build_dir', type=Path, nargs='?', default=Path('build'))
parser.add_argument('--job', default='main')
args = parser.parse_args()
aux = (args.build_dir / (args.job + '.aux')).read_text()
log = (args.build_dir / (args.job + '.log')).read_text()
match = re.search(r'\\newlabel\{page:main-last\}\{\{[^}]*\}\{(\d+)\}', aux)
if not match:
    raise SystemExit('FAIL: missing main-text page marker; compile to convergence first.')
pages = int(match.group(1))
if pages > 9:
    raise SystemExit(f'FAIL: main text ends on page {pages}, exceeding the 9-page limit.')
problems = [line for line in log.splitlines()
            if any(word in line for word in ('undefined', 'multiply defined',
                                             'Overfull', 'Float too large', 'LaTeX Error'))]
if problems:
    raise SystemExit('FAIL: unresolved layout/reference diagnostics:\n' + '\n'.join(problems))
# Also catch a main-text float deferred past the body marker.
for label, page in re.findall(r'\\newlabel\{([^}]+)\}\{\{[^}]*\}\{(\d+)\}', aux):
    if (label.startswith('tab:main-') or label == 'fig:ceiling_budget') and int(page) > pages:
        raise SystemExit(f'FAIL: main-text float {label} appears after the body on page {page}.')
print(f'PASS: main text ends on page {pages}/9; no unresolved references or overflowing content.')
