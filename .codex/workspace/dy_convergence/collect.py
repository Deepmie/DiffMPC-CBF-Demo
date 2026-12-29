from probe import *
from exp.env.worker import _make_idm_policy, _action_to_ctrl


def collect(seed):
    env = MetaDriveEnv(get_config(5, 203 if seed < 208 else 208, False))
    try:
        env.reset(seed=seed)
        tr = EnvTransitor(env, 15, 0.1, 10.0, 3, 2.5)
        tr.init_object()
        driver = _make_idm_policy(env, seed)
        prev = 0.0
        samples = []
        for k in range(300):
            if k % 5 == 0:
                samples.append((k, *scene(tr, prev)))
            action = driver.act()
            a, prev = _action_to_ctrl(env.agent, env, action)
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        driver.destroy()
        torch.save(samples, f"data/idm_{seed}.pt")
        print(seed, len(samples), info["route_completion"], info["arrive_dest"])
    finally:
        env.close()


if __name__ == "__main__":
    collect(int(sys.argv[1]))
