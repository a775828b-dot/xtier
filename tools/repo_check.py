"""Checks of this repository that need no GPU, no torch and no SGLang (CI runs them). Exit status 1 on a finding.

- every Python file parses, every shell script passes bash -n, no Windows line ends;
- xtier/env_names.txt lists every XTIER_* setting the sources read (the plugin warns at start about settings not listed;
  --write rewrites it), and every name the run scripts and console entries of configs/ set is one of them;
- every function of the native libraries the Python side names exists in csrc/, and the headers in csrc/include/ declare
  all exports of the engine, mailbox and kvstore libraries (the .cpp files include them, so the compiler checks types);
- a tests/*_check.py that can print FAIL can also exit non-zero.

  python tools/repo_check.py [--write]
"""
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('xtier', 'csrc', 'tools', 'tests', 'bench')
SUFFIXES = {'.py', '.cpp', '.h', '.sh', '.txt', '.md', '.toml', '.yml'}
NAME = re.compile(r'\bXTIER_[A-Z0-9_]*[A-Z0-9]\b')
PY_ENV = re.compile(
    r'''(?:os\.environ(?:\.(?:get|pop|setdefault))?|os\.getenv|\benv(?:iron)?\.get'''
    r'''|\b_?env(?:_[a-z]+)?|\b_(?:flag|int|float|hardware)|\bper_rank|\benv_value)\s*[\(\[]\s*['"](XTIER_[A-Z0-9_]*[A-Z0-9])['"]'''
    r'''|['"](XTIER_[A-Z0-9_]*[A-Z0-9])['"]\s+(?:not\s+)?in\s+os\.environ'''
)
findings = []


def files(*dirs, suffixes=SUFFIXES):
    for d in dirs:
        for p in sorted((ROOT / d).rglob('*')):
            if p.is_file() and p.suffix in suffixes and '__pycache__' not in p.parts and 'results' not in p.parts:
                yield p


def text(p):
    return p.read_bytes().decode('utf-8', 'replace')


def syntax():
    for p in files(*SOURCES, 'configs', suffixes={'.py'}):
        try:
            ast.parse(text(p))
        except SyntaxError as e:
            findings.append(f'{p.relative_to(ROOT)}: {e}')
    bash = shutil.which('bash')
    for p in files(*SOURCES, 'configs', suffixes={'.sh'}):
        if bash and subprocess.run([bash, '-n', str(p)], capture_output=True).returncode:
            findings.append(f'{p.relative_to(ROOT)}: bash -n fails')
    for p in files(*SOURCES, 'configs', 'docs'):
        if b'\r' in p.read_bytes():
            findings.append(f'{p.relative_to(ROOT)}: Windows line ends')


def settings(write):
    known = set()
    listing = ROOT / 'xtier' / 'env_names.txt'
    for p in files(*SOURCES, suffixes={'.py'}):
        s = text(p)
        for a, b in PY_ENV.findall(s):
            known.add(a or b)
        for m in re.finditer(r'\bENV_NEW\s*=\s*\{([^}]*)\}', s, re.S):
            known.update(NAME.findall(m.group(1)))
    for p in files(*SOURCES, suffixes={'.cpp', '.h'}):
        known.update(re.findall(r'\bgetenv\(\s*"(XTIER_[A-Z0-9_]*[A-Z0-9])"\s*\)', text(p)))
    for p in files(*SOURCES, 'configs', suffixes={'.sh'}):
        known.update(re.findall(r'\$\{?(XTIER_[A-Z0-9_]*[A-Z0-9])\b', text(p)))
    wanted = ''.join(f'{n}\n' for n in sorted(known)).encode()
    if write:
        listing.write_bytes(wanted)
    elif not listing.exists() or listing.read_bytes() != wanted:
        findings.append('xtier/env_names.txt is out of date: tools/repo_check.py --write')
    for p in files('configs', suffixes={'.py', '.sh'}):
        for n in sorted(set(NAME.findall(text(p))) - known):
            findings.append(f'{p.relative_to(ROOT)}: sets {n}, which nothing reads')


def natives():
    csrc = '\n'.join(text(p) for p in files('csrc', suffixes={'.cpp', '.h'}))
    python = '\n'.join(text(p) for p in files('xtier', suffixes={'.py'}))
    used = set(re.findall(r'\b(?:lib|c)\.(xtier_[a-z0-9_]+)\b', python))
    for p in (ROOT / 'xtier/engine/__init__.py', ROOT / 'xtier/tables/__init__.py', ROOT / 'xtier/kvstore/native.py'):
        used |= set(re.findall(r"'(xtier_[a-z0-9_]+)'", text(p)))
    for name in sorted(used):
        if not re.search(rf'\b{name}\b', csrc):
            findings.append(f'xtier/ calls {name}, which csrc/ does not define')
    for header, impls, prefix in (
        ('xtier_mailbox.h', ('csrc/mailbox/mailbox.cpp',), 'xtier_mailbox_[a-z0-9_]+'),
        ('xtier_kvstore.h', ('csrc/kvstore/kvstore.cpp',), 'xtier_kv_[a-z0-9_]+'),
        ('xtier_engine.h', ('csrc/engine/dispatch.cpp', 'csrc/cold/store.cpp'), 'xtier_[a-z0-9_]+'),
    ):
        impl_text = '\n'.join(text(ROOT / c) for c in impls)
        exports = set(re.findall(rf'^[a-zA-Z_][^\n(]*\b({prefix})\(', impl_text, re.M))
        declared = set(re.findall(rf'^[a-zA-Z_][^\n(]*\b({prefix})\(', text(ROOT / 'csrc/include' / header), re.M))
        for name in sorted(exports ^ declared):
            where = '+'.join(Path(c).name for c in impls) if name in exports else header
            findings.append(f'{name}: in {where} only')


def tests():
    for p in files('tests', suffixes={'.py'}):
        s = text(p)
        if p.name.endswith('_check.py') and 'FAIL' in s and not re.search(r'sys\.exit|raise SystemExit', s):
            findings.append(f'{p.relative_to(ROOT)}: can print FAIL but always exits 0')


syntax()
settings('--write' in sys.argv)
natives()
tests()
for f in findings:
    print(f)
print(f'{len(findings)} findings')
sys.exit(1 if findings else 0)
