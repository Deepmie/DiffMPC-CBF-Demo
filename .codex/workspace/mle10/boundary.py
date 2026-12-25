"""Construct the endpoint-query correction for local testing and review."""
from pathlib import Path
import difflib
src=Path('examples/metadrive-parallel/experiments/ct-br-mle/env/transitor.py')
s=(Path('../../..')/src).read_text()
needle='            nleft[i, 0], nright[i, 0] = self._clearance(pref[i], psiref[i, 0], pavement)'
repl='''            dl, dr = self._clearance(pref[i], psiref[i, 0], pavement)
            # At a clipped route end the float32 point can lie outside the end cap.
            # Query one centimetre inside the lane, keeping the MPC reference unchanged.
            if dl == 0.0 and dr == 0.0 and s_clip == lane.length and lane.length > 0:
                sample_s = lane.length - min(0.01, 0.5 * lane.length)
                dl, dr = self._clearance(
                    lane.position(sample_s, 0.0), lane.heading_theta_at(sample_s), pavement
                )
            nleft[i, 0], nright[i, 0] = dl, dr'''
assert needle in s
out=s.replace(needle,repl)
Path('endpoint.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),out.splitlines(True),'a/'+str(src),'b/'+str(src))))
Path('mle/env/endpoint_test.py').write_text(out)
