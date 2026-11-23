"""Validate and export the maintained notebook without rebuilding historical sections."""
from pathlib import Path
import ast
import nbformat


def main():
    root = Path(__file__).resolve().parent
    notebook = nbformat.read(root / 'Daphnet_FoG_Research.ipynb', as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
    from export_results import export_results
    export_results()
    print('Validated and exported the maintained research notebook.')


if __name__ == '__main__':
    main()
