"""Check constructor calls without spawning environments or running training."""
from unittest.mock import Mock
import inspect
import drive.main, mle.main
for module in (drive.main, mle.main):

    def check_env(**kw):
        env_sig.bind(**kw)
        return Mock()

    def check_trainer(**kw):
        trainer_sig.bind(**kw)
        m = kw['mpc']
        assert m._barrier._road_margin == .15
        print(module.__name__, m._slack_weight, m._barrier._road_margin)
        return Mock()

    env_sig = inspect.signature(module.ParallelEnv)
    trainer_sig = inspect.signature(module.Trainer)
    module.ParallelEnv = check_env
    module.Trainer = check_trainer
    module.main()
