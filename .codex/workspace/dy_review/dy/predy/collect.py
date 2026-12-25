"""Collect contiguous MetaDrive transitions. An episode ends at reset or first contact."""
from pathlib import Path
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from ..env.config import get_config

DT = 0.1
LOW = np.array([-5., -np.deg2rad(40.)])
HIGH = np.array([2.8, np.deg2rad(40.)])


def state(car):
    psi = car.heading_theta
    vx, vy = car.velocity
    return np.array([*car.position, psi, car.speed, -np.sin(psi)*vx + np.cos(psi)*vy,
                     car.body.getAngularVelocity()[2], car.steering*np.deg2rad(car.max_steering)])


def limits(car, physics_dt):
    if car.enable_reverse:
        raise ValueError('This dataset assumes forward driving with brake, not reverse.')
    return (4*car.config['max_engine_force']/car.MASS,
            4*car.config['max_brake_force']/(car.MASS*physics_dt),
            np.deg2rad(car.max_steering))


def to_action(u, factors):
    engine, brake, angle = factors
    a, delta = np.clip(u, LOW, HIGH)
    return np.clip([delta/angle, a/(engine if a >= 0 else brake)], -1., 1.).astype(np.float32)


def control(action, factors):
    engine, brake, angle = factors
    steer, throttle = np.clip(np.asarray(action, dtype=float), -1., 1.)
    return np.array([throttle*(engine if throttle >= 0 else brake), steer*angle])


def episode(env, seed, repeat, mode, steps, random_seed, sampler=None):
    rng = np.random.default_rng(random_seed)
    env.reset(seed=seed)
    car = env.agent
    physics_dt = env.config['physics_world_step_size']
    if not np.isclose(physics_dt * env.config['decision_repeat'], DT):
        raise ValueError('Expected 0.1 s control period.')
    factors = limits(car, physics_dt)
    policy = IDMPolicy(car, int(rng.integers(2**31)))
    policy.NORMAL_SPEED = [36, 30, 42, 24][repeat % 4]
    policy.reset()
    if sampler is not None:
        sampler.reset(env)
    noise = np.zeros(2)
    start = int(rng.integers(18, 49))
    knots = np.arange(0, steps+5, 4)
    targets = rng.uniform(LOW, HIGH, size=(len(knots), 2))
    states, controls, actions, flags, status = [state(car)], [], [], [], []
    try:
        for step in range(steps):
            u = np.clip(control(policy.act(), factors), LOW, HIGH)
            code = -1
            if mode == 'noisy' and step >= start:
                noise = .85*noise + np.sqrt(1-.85**2)*rng.normal(size=2)*[1.5, np.deg2rad(10)]
                u += noise
            elif mode == 'random' and step >= start:
                u = np.array([np.interp(step-start, knots, seq) for seq in targets.T])
            elif mode == 'mpc':
                proposal, code = sampler.act(states[-1])
                # On nonconvergence, execute the IDM proposal and keep its actual label.
                if proposal is not None:
                    u = proposal
            if not np.isfinite(u).all():
                raise ValueError((seed, step, u))
            action = to_action(u, factors)
            _, _, term, trunc, info = env.step(action)
            applied = np.array([car.steering, car.throttle_brake])
            if not np.allclose(action, applied, atol=1e-6, rtol=0):
                raise RuntimeError('External control overridden by environment policy.')
            controls.append(control(applied, factors))
            actions.append(applied)
            states.append(state(car))
            crash = bool(info['crash'])
            flags.append([crash, info['out_of_road'], info['arrive_dest'], term, trunc])
            status.append(code)
            if term or trunc or crash:
                break
    finally:
        policy.destroy()
    return dict(seed=seed, repeat=repeat, mode=mode, random_seed=random_seed, dt=DT,
                states=np.stack(states), controls=np.stack(controls), actions=np.stack(actions),
                crash=np.array(flags, bool)[:, 0], out=np.array(flags, bool)[:, 1],
                arrive=np.array(flags, bool)[:, 2], terminated=np.array(flags, bool)[:, 3],
                truncated=np.array(flags, bool)[:, 4], sqp_status=np.asarray(status))


def collect(path, seeds, modes, repeats, steps, random_seed, device):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    env = MetaDriveEnv(get_config(10, 201, False))
    sampler = None
    if 'mpc' in modes:
        from .mpc_sampler import Sampler
        sampler = Sampler(device)
    try:
        for seed in seeds:
            for repeat in range(repeats):
                for mode in modes:
                    sub = np.random.SeedSequence([random_seed, seed, repeat,
                             ('idm','noisy','random','mpc').index(mode)]).generate_state(1)[0]
                    data = episode(env, seed, repeat, mode, steps, int(sub),
                                   sampler if mode == 'mpc' else None)
                    np.savez_compressed(path/f'{seed}_{mode}_{repeat:03d}.npz', **data)
                    d = np.rad2deg(np.abs(data['controls'][:, 1]))
                    print(seed, mode, repeat, len(d), 'large', (d>20).sum(),
                          'crash', data['crash'].any(), 'out', data['out'].any(), flush=True)
    finally:
        env.close()
