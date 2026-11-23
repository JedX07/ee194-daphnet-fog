"""Create and verify a GitHub-ready source archive, without local environments or logs."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
LEGACY = {
    'project_report.py', 'latex_report.py', 'project_notebook.py',
    'quality_notebook.py', 'engineering_notebook.py', 'signal_notebook.py',
    'fog_demo.py', 'engineering_demo.py',
}
TOP_FILES = {
    'README', 'README.md', 'RESEARCH_README.md', '.gitignore', '.gitattributes',
    'requirements.txt', 'requirements-lock.txt', 'Daphnet_FoG_Research.ipynb',
    'Daphnet_FoG_Research.html', 'Final Project Proposal.pdf',
}


def project_files():
    files = [p for p in ROOT.iterdir() if p.is_file() and
             (p.name in TOP_FILES or (p.suffix == '.py' and p.name not in LEGACY))]
    for folder in ['dataset', 'doc', 'scripts', 'analysis']:
        for path in (ROOT / folder).rglob('*'):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if any(part in {'__pycache__', '.ipynb_checkpoints', '.DS_Store'} for part in rel.parts):
                continue
            if path.suffix in {'.log', '.aux', '.out', '.tmp', '.pyc', '.zip'}:
                continue
            if path.name.startswith('PROJECT_REPORT.') or path.name == 'cleanup_manifest.json':
                continue
            if path.parent == OUT / 'figures' and path.suffix == '.pdf':
                continue
            files.append(path)
    return sorted(set(files))


def package_project():
    files = project_files()
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    # The archive's code provenance describes only the included Python modules.
    code = {p.name: manifest[p.name] for p in files if p.parent == ROOT and p.suffix == '.py'}
    code_blob = (json.dumps(code, indent=2) + '\n').encode()
    manifest['analysis/code_manifest.json'] = hashlib.sha256(code_blob).hexdigest()
    for p in files:
        if p.stat().st_size >= 100 * 1024 * 1024:
            raise ValueError(f'File exceeds the archive upload-size guard: {p.name}')
    prefix = 'Daphnet_FoG_GitHub_Ready'
    archive = ROOT / (prefix + '.zip')
    temporary = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for path in files:
            rel = str(path.relative_to(ROOT))
            if rel == 'analysis/code_manifest.json':
                zipped.writestr(prefix + '/' + rel, code_blob)
            else:
                zipped.write(path, prefix + '/' + rel)
        zipped.writestr(prefix + '/PACKAGE_MANIFEST.json', json.dumps({'files': manifest}, indent=2) + '\n')
    with zipfile.ZipFile(temporary) as zipped:
        assert zipped.testzip() is None
        for name, digest in manifest.items():
            assert hashlib.sha256(zipped.read(prefix + '/' + name)).hexdigest() == digest, name
        assert sum(name.startswith(prefix + '/dataset/') and name.endswith('.txt')
                   for name in zipped.namelist()) == 17
        assert prefix + '/README.md' in zipped.namelist()
    temporary.replace(archive)
    print(f'Created {archive.name}: {archive.stat().st_size / 1e6:.1f} MB; {len(files)} files; hashes verified.')
    return archive


if __name__ == '__main__':
    package_project()
