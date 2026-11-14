"""Static anonymous-artifact checks; never runs training, cloud jobs, or network calls."""
from pathlib import Path
import ast, csv, gzip, hashlib, json, os, re, sys
import nbformat
from IPython.core.inputtransformer2 import TransformerManager
ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'docs/NOTEBOOK_MANIFEST.json').read_text(encoding='utf-8'))
transform = TransformerManager()
issues = []
checks = {'notebooks': 0, 'code_cells': 0, 'python_modules': 0, 'primary_cells': 0}
for entry in manifest:
    path = ROOT / entry['path']
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], entry['path']
    for i, cell in enumerate(nb.cells):
        assert not cell.get('attachments'), (entry['path'], 'embedded attachment')
        if cell.cell_type == 'code':
            assert cell.execution_count is None and not cell.outputs
            try:
                compile(transform.transform_cell(cell.source), entry['path'] + ':' + str(i), 'exec')
            except Exception as exc:
                issues.append({'file': entry['path'], 'cell': i, 'kind': type(exc).__name__, 'message': str(exc).splitlines()[0]})
            checks['code_cells'] += 1
    checks['notebooks'] += 1
for path in (ROOT / 'src').rglob('*.py'):
    try: ast.parse(path.read_text(encoding='utf-8'), filename=str(path.relative_to(ROOT)))
    except SyntaxError as exc: issues.append({'file': path.relative_to(ROOT).as_posix(), 'kind': 'SyntaxError', 'message': exc.msg, 'line': exc.lineno})
    checks['python_modules'] += 1
# These patterns concern direct author identifiers, personal paths and obvious tokens.
# Rebuild as split strings to keep the checker itself free of identifying terms.
# Author-specific terms are supplied locally, never encoded in this public checker.
identity_patterns = [re.escape(term) for term in os.environ.get('REVIEW_PRIVATE_IDENTITY_TERMS', '').splitlines() if term]
identity_patterns += [r'(?i)[A-Z]:(?:\\+|/+)' + 'Users' + r'(?:\\+|/+)(?!PUBLIC|ANONYMOUS)[^\\/\s\"\']+',
                      r'(?:ghp_|github_pat_|sk-proj-)[A-Za-z0-9_\-]{16,}']

for path in ROOT.rglob('*'):
    if not path.is_file() or '.git' in path.parts: continue
    if path.suffix in {'.png', '.jpg', '.jpeg', '.pdf', '.zip'}: continue
    if path.name.endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8') as f: body = f.read()
    else: body = path.read_text(encoding='utf-8-sig')
    for pattern in identity_patterns:
        if re.search(pattern, body): issues.append({'file':path.relative_to(ROOT).as_posix(), 'kind':'IdentityOrSecretPattern'})
    if re.search(r'(?i)\b(?:api_key|api_token|password|secret_key)\s*[:=]\s*[\"\'][A-Za-z0-9_\-]{16,}[\"\']',body):
        issues.append({'file':path.relative_to(ROOT).as_posix(), 'kind':'LiteralCredentialCandidate'})
with (ROOT / 'results/COMPACT_112_CELLS_ALL_NINE_METRICS.csv').open(encoding='utf-8-sig', newline='') as f: rows = list(csv.DictReader(f))
assert len(rows) == 112
assert len({(r['measure'],r['cell'],r['scope']) for r in rows}) == 112
assert len({r['measure'] for r in rows}) == 7 and len({r['cell'] for r in rows}) == 4 and len({r['scope'] for r in rows}) == 4
assert all(float(r['Active_Share_percent']) >= 0 for r in rows)
checks['primary_cells'] = len(rows)
# Scholarly/template attributions are intentionally retained.
style_hashes = {'aaai2027.sty':'01990f8d3716f8e39c5b28a7478f3ac6e28630d1161de6105a7217f5e7f60e43',
                'aaai2027.bst':'5db7765ba99de5c1e4686f9b3940a0add9c5e702f2164514462bec130ccb6e3c'}
for name, digest in style_hashes.items(): assert hashlib.sha256((ROOT/'paper'/name).read_bytes()).hexdigest() == digest
print(json.dumps({'checks':checks,'issues':issues,'status':'PASS' if not issues else 'NEEDS_REVIEW'},indent=2))
if issues: sys.exit(1)
