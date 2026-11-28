"""Restart and execute the integrated notebook in a kernel matching this Python."""
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from ipykernel.kernelspec import install
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
notebook = ROOT / "gym_occupancy_forecasting.ipynb"


def report_cell(cell, cell_index):
    if cell.cell_type == "code":
        print(f"cell {cell_index:02d} {cell.source.splitlines()[0][:80]}",flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rsf-kernel-") as prefix:
        install(prefix=prefix,kernel_name="rsf-run-all",display_name="RSF Run All")
        original = os.environ.get("JUPYTER_PATH","")
        os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None,[str(Path(prefix)/"share/jupyter"),original]))
        source = nbformat.read(notebook,as_version=4)
        client = NotebookClient(source,timeout=1800,kernel_name="rsf-run-all",on_cell_start=report_cell,
                                resources={"metadata":{"path":str(ROOT)}})
        print(f"Run All with {sys.executable}",flush=True)
        client.execute()
        nbformat.validate(source)
        nbformat.write(source,notebook)
        print(f"PASS · {sum(cell.cell_type=='code' for cell in source.cells)} code cells · 0 errors",flush=True)
