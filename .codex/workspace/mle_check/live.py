"""Check the current source on a recorded batch, with outputs isolated in a temporary directory."""
import re
from pathlib import Path
import tempfile,sys,subprocess
root=Path('../../..')
with tempfile.TemporaryDirectory(dir='.') as tmp:
    path=Path(tmp)
    (path/'sync.py').write_text(Path('sync.py').read_text().replace("root=Path('../../..')","root=Path('../../../..')"))
    subprocess.run([sys.executable,'sync.py'],cwd=path,check=True)
    (path/'test_batch.py').write_text(Path('test_batch.py').read_text().replace('../mle10','../../mle10'))
    subprocess.run([sys.executable,'test_batch.py'],cwd=path,check=True)
