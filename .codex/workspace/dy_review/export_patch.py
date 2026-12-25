from pathlib import Path
import difflib
folder='examples/metadrive-parallel/experiments/dy-ctbr-mle'
paths=['pretrain_dynamic_v2.py','predy/collect.py','predy/offline.py','predy/mpc_sampler.py']
with open('pretrain_dynamic_v2.patch','w') as out:
    for path in paths:
        code=(Path('dy')/path).read_text()
        # The original experiment is a script directory with top-level system, env and predy.
        code=code.replace('from diffmpc_cbf_cp','from diffmpc_cbf').replace('from ..system','from system').replace('from ..env','from env').replace('from .predy.','from predy.')
        name=f'{folder}/{path}'
        print(f'diff --git a/{name} b/{name}\nnew file mode 100644',file=out)
        out.writelines(difflib.unified_diff([],code.splitlines(True),fromfile='/dev/null',tofile='b/'+name))
