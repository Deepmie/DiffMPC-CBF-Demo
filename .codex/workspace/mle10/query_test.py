from analysis import *
from mle.env.transitor import EnvTransitor
from mle.env.endpoint_test import EnvTransitor as Patched
from mle.env import get_config
from metadrive import MetaDriveEnv
def test(seq,speed):
    seed=seq[0]['seed']
    env=MetaDriveEnv(get_config(10,201,False))
    try:
        env.reset(seed=seed)
        a,b=[cls(env,15,.1,speed,3,2.5) for cls in (EnvTransitor,Patched)]
        a.init_object();b.init_object()
        zero=0
        for r in seq:
            if r['k']>=len(seq)-15:
                def get(t):
                    return np.column_stack(t._path_planning(*[np.zeros(sh,np.float32) for sh in [(16,2),(16,1),(16,1),(16,1),(16,1)]]))
                x,y=get(a),get(b)
                np.testing.assert_allclose(x,np.column_stack([r['pref'],r['psi'],r['left'],r['right'],r['vr']]),atol=1e-5)
                mask=x[:,3:5].sum(1)==0.
                zero+=mask.sum()
                np.testing.assert_array_equal(x[~mask],y[~mask])
                np.testing.assert_array_equal(x[:,[0,1,2,5]],y[:,[0,1,2,5]])
                np.testing.assert_allclose(y[mask,3:5].sum(1),10.5,atol=.01)
            env.step(np.array(r['act'],np.float32))
        print(speed,seed,'zero width nodes restored',zero)
    finally:env.close()
for tag,speed,ids in [('base',10.,[201,206,208,209,210]),('slow',8.,[201,208,209,210])]:
    data=read(tag)
    for seed in ids:test(data[seed],speed)
