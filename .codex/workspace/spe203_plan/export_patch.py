"""Export the planning changes, without workspace imports and tracing code."""
from pathlib import Path
import difflib

folder = Path('examples/metadrive-parallel/experiments/ct-br-spe')
patch = []
for fname in ['env/reference.py', 'env/transitor.py', 'env/worker.py', 'main.py']:
    path = folder / fname
    old = (Path('../../..') / path).read_text() if fname != 'env/reference.py' else ''
    new = (Path('drive') / fname).read_text()
    if fname == 'main.py':
        new = old.replace('W, eps, device, dtype)', 'W, eps, delta_t, device, dtype)')
    if fname == 'env/worker.py':
        start = '                pref, psiref, nleft, nright, vref = transitor'
        end = "                result = 'ready'"
        begin = '                transitor._predict_traffic_info('
        new = "import os\n" + old[:old.index(start)] + new[new.index(begin):new.
                                                           index(end)] + old[old.index(end):]
    patch.append(f'diff --git a/{path} b/{path}\n')
    if not old:
        patch.append('new file mode 100644\n')
    for line in difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                     f'a/{path}' if old else '/dev/null', f'b/{path}'):
        patch.append(line if line.endswith('\n') else line + '\n\\ No newline at end of file\n')
Path('planner.patch').write_text(''.join(patch))
