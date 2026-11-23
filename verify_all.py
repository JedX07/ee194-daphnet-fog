"""Run the current submission checks without refitting or generating removed reports."""
from pathlib import Path
import ast
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import nbformat

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    'verify_analysis.py', 'signal_checks.py', 'verify_quality_fix.py',
    'verify_engineering.py', 'verify_spectral.py', 'verify_replay.py',
    'verify_project.py',
]


def main():
    result = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': {name: importlib.metadata.version(name) for name in [
            'numpy', 'pandas', 'scipy', 'scikit-learn', 'pyarrow', 'pypdf', 'nbformat',
        ]},
        'checks': [],
        'document_checks': 'Not applicable: standalone project-report documents are not part of this submission.',
        'models_refitted': False,
    }
    for script in SCRIPTS:
        start = time.monotonic()
        run = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT,
                             capture_output=True, text=True)
        result['checks'].append({
            'check': script, 'passed': run.returncode == 0,
            'seconds': round(time.monotonic() - start, 2),
            'stdout': run.stdout, 'stderr': run.stderr,
        })
        print(('PASS ' if run.returncode == 0 else 'FAIL ') + script, flush=True)
        if run.returncode:
            print(run.stdout + run.stderr, flush=True)
    try:
        notebook = nbformat.read(ROOT / 'Daphnet_FoG_Research.ipynb', as_version=4)
        nbformat.validate(notebook)
        assert 'widgets' not in notebook.metadata, 'Saved widget state is not supported.'
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                ast.parse(cell.source)
                for output in cell.get('outputs', []):
                    assert output.output_type != 'error', 'Saved notebook error.'
                    assert not any('application/vnd.jupyter.widget' in key
                                   for key in output.get('data', {}))
        for path in ROOT.glob('*.py'):
            ast.parse(path.read_text(), filename=path.name)
        result['checks'].append({'check': 'Notebook schema, saved outputs and Python syntax', 'passed': True})
    except Exception as exc:
        result['checks'].append({'check': 'Notebook schema, saved outputs and Python syntax',
                                 'passed': False, 'error': str(exc)})
    result['passed'] = all(check['passed'] for check in result['checks'])
    (ROOT / 'analysis/runtime_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print('All checks passed.' if result['passed'] else 'Some checks failed.', flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
