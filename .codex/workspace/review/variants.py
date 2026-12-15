from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
for variant in ['heading','analytic','both','recommended']:
 dst=root/variant
 shutil.copytree(root/'current',dst,ignore=shutil.ignore_patterns('runs','__pycache__'))
 ref=(root.parent/'metadrive_parallel/system.py').read_text()
 system=dst/'metadrive_parallel/system.py'
 s=system.read_text()
 if variant in ('both','analytic'):
  i=s.index('    def _get_hidden')
  s=s[:i]+ref[ref.index('    def get_cost'):ref.index('    def _get_hidden')]+s[i:]
 if variant!='analytic':
  i=s.index('    def _get_hidden',s.index('class MetaDriveDynamic'))
  s=s[:i]+ref[ref.index('    def heading_curvature'):ref.index('    def _get_hidden',ref.index('class MetaDriveDynamic'))]+s[i:]
  p=dst/'diffmpc_cbf_cp/diffmpc_cbf_parallel.py'
  code=p.read_text()
  ref=(root.parent/p.relative_to(dst)).read_text()
  code=code[:code.index('        # if self._two_order_mode')]+ref[ref.index("        if self._two_order_mode == 'heading':"):ref.index('        _Q[:, self._T,')]+code[code.index('        _Q[:, self._T,'):]
  p.write_text(code.replace("# 'full', 'nodv'", "# 'heading', 'nodv'"))
  p=dst/'metadrive_parallel/main.py'
  p.write_text(p.read_text().replace('        dtype      = dtype,',"        two_order_mode = 'heading',\n        dtype      = dtype,"))
 system.write_text(s)
