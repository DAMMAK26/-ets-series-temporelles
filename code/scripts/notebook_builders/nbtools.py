import nbformat as nbf


def build(cells, path):
    nb = nbf.v4.new_notebook()
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        out.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb["cells"] = out
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    nbf.write(nb, path)


SETUP = r'''
import sys, os, warnings
sys.path.insert(0, os.path.abspath(os.path.join("..", "code")))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from ets import plotting as P, research as Rs
from ets.plotting import save, band, bootstrap_ci, ci_table
P.setup()
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)

# ---- exécution : par défaut, les notebooks LISENT les résultats en cache (results/...) ----
SIZE = "full"
RUN = {p: False for p in Rs.PARTS}          # True pour recalculer une partie dans le notebook
def get(part):
    return Rs.run_part(part, SIZE) if RUN[part] else Rs.get(part)
def frame(part):
    d = get(part)
    ok = [v for v in d.values() if "error" not in v]
    print(f"[{part}] {len(ok)} résultats, {len(d) - len(ok)} échecs")
    return ok
'''
