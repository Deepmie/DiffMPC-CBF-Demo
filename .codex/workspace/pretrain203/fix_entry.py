from pathlib import Path
import difflib
chunks=[]
for variant,folder in [('spe','drive'),('mle','mle')]:
    dest='examples/metadrive-parallel/experiments/ct-br-'+variant+'/main.py'
    def adapt(s):
        if variant=='spe':
            return s.replace('L_body, W, eps, delta_t, device, dtype)','L_body, W, eps, delta_t, 0.15, device, dtype)')
        return (s.replace('        seeds = seeds,','        aref = 2.5,\n        seeds = seeds,')
                .replace('    L: float  = 4.51','    L: float  = 4.515')
                .replace('T, L, delta_t, eps, device, dtype)','T, 2.46894, 1.4166, delta_t, 0.55, eps, device, dtype)')
                .replace('L, W, eps, device, dtype)','L, W, eps, delta_t, 0.15, device, dtype)'))
    path=Path(folder)/'main.py'
    s=path.read_text()
    if 'delta_t, 0.15, device, dtype)' not in s:path.write_text(adapt(s))
    old=Path('../../..',dest).read_text()
    chunks.extend(difflib.unified_diff(old.splitlines(True),adapt(old).splitlines(True),'a/'+dest,'b/'+dest))
Path('entry.patch').write_text(''.join(chunks))
