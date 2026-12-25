"""Export the four training changes without the isolated package names or replay hooks."""
from pathlib import Path
import difflib

folder = Path('examples/metadrive-parallel/experiments/ct-br-spe')
patch=[]
for fname in ['system.py', 'main.py', 'trainer.py', 'env/transitor.py']:
    path = folder/fname
    old = (Path('../../..')/path).read_text()
    new = (Path('drive')/fname).read_text().replace('from diffmpc_cbf_cp','from diffmpc_cbf')
    for name in ['net','system','env','trainer']:
        new = new.replace(f'from .{name} import',f'from {name} import')
    if fname=='main.py':
        new = new.replace('from pathlib import Path',"""import sys
sys.path.append('examples/metadrive-parallel')
from pathlib import Path""").replace("Path(__file__).resolve().parents[1] / 'log'", "Path('./log/ct-br-spe')")
    for line in difflib.unified_diff(old.splitlines(True),new.splitlines(True),f'a/{path}',f'b/{path}'):
        patch.append(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n')
Path('spe203.patch').write_text(''.join(patch))
