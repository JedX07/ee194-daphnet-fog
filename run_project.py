"""Reproduce numerical experiments (optional), notebook, reports and presentation."""
from pathlib import Path
import argparse
import sys
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent

def run(refit=False):
    import os
    os.chdir(ROOT)
    if refit:
        from fog_analysis import run_experiment
        from feature_analysis import run_feature_analysis
        run_experiment();run_feature_analysis(force=True)
    from engineering_analysis import run_engineering_analysis
    run_engineering_analysis(force=refit)
    from signal_checks import run_signal_checks
    from spectral_analysis import run_spectral_analysis
    run_signal_checks();run_spectral_analysis(force=refit)
    from fog_report import make_report
    make_report()
    path=ROOT/'Daphnet_FoG_Research.ipynb';nb=nbformat.read(path,as_version=4)
    for cell in nb.cells:
        if cell.cell_type=='code' and 'RUN_EXPERIMENT =' in cell.source:
            import re
            cell.source=re.sub(r'RUN_EXPERIMENT = (True|False)','RUN_EXPERIMENT = False',cell.source)
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    client=NotebookClient(nb,timeout=3600,km=manager,resources={'metadata':{'path':str(ROOT)}})
    client.on_cell_complete=lambda cell,cell_index:print(f'Notebook cell {cell_index+1} complete',flush=True)
    try:client.execute()
    finally:
        nbformat.write(nb,path)
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    from build_presentation import make_presentation
    from export_results import export_results
    make_presentation();export_results()
    print('Project outputs reproduced. Use --refit to recompute the main, feature, spectral and controller studies.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--refit',action='store_true',help='Refit nested experiments instead of reusing verified cached fits.')
    args=parser.parse_args()
    run(args.refit)
