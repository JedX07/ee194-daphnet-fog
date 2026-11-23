"""Refresh readable HTML artifacts and code provenance without refitting models."""
from pathlib import Path
import base64
import hashlib
import json
import sys
import nbformat
from nbconvert import HTMLExporter
from traitlets.config import Config
from fog_analysis import ROOT,OUT

def export_results():
    from research_integration import sync_manuscript
    sync_manuscript()
    config=Config();config.HTMLExporter.embed_images=True
    config.HTMLExporter.exclude_input=True
    nb=nbformat.read(ROOT/'Daphnet_FoG_Research.ipynb',as_version=4)
    # A paper-style HTML export uses static replay figures, without a live kernel.
    for cell in nb.cells:
        if cell.cell_type != 'code':continue
        widget_outputs = [o for o in cell.get('outputs',[]) if
            'application/vnd.jupyter.widget-view+json' in o.get('data',{})]
        if not widget_outputs:continue
        cell.outputs = [o for o in cell.outputs if o not in widget_outputs]
        name = 'cue_aware_replay' if 'make_engineering_demo' in cell.source else 'replay'
        data=base64.b64encode((OUT/f'figures/{name}.png').read_bytes()).decode()
        cell.outputs.append(nbformat.v4.new_output('display_data',data={
            'image/png':data,'text/plain':'Static replay; use JupyterLab for live controls.'}))
    nb.metadata.pop('widgets',None)
    templates=Path(sys.base_prefix)/'share/jupyter/nbconvert/templates'
    extra=[str(templates)] if templates.is_dir() else []
    body,_=HTMLExporter(config=config,extra_template_basedirs=extra,extra_template_paths=extra).from_notebook_node(nb,resources={'metadata':{
        'name':'Wearable Accelerometer Detection of Freezing of Gait in Parkinson’s Disease'}})
    (ROOT/'Daphnet_FoG_Research.html').write_text(body)
    paths=sorted(ROOT.glob('*.py'))+[ROOT/'requirements-lock.txt']
    (OUT/'code_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
    print('Refreshed notebook HTML and code provenance.')

if __name__=='__main__':export_results()
