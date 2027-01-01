from metadrive.envs import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from typing import Dict

def get_config(num_scenarios: int, start_seed: int, use_policy: bool=False) -> Dict:
    config = dict(
        num_scenarios           = num_scenarios,
        start_seed              = start_seed,
        map                     = 'O',
        random_lane_width       = False,       # 车道宽固定 3.5 m
        random_lane_num         = False,       # 车道数固定为默认 3
        random_spawn_lane_index = False,       # 自车固定在出生道路的 0 号车道
        random_traffic          = False,       # 车流由场景种子决定，每次 reset 相同
        traffic_density         = 0.1,
        traffic_mode            = 'trigger',
        accident_prob           = 0.0,
        discrete_action         = False,       # 动作 [转向, 油门]，范围 [-1, 1]
        out_of_road_done        = True,
        crash_vehicle_done      = True,
        crash_object_done       = True,
        horizon                 = 1000,
    )
    if use_policy: config['agent_policy']  = IDMPolicy
    return config


render_kwargs = dict(
    mode                    = "topdown",
    window                  = False,
    film_size               = (800, 800),
    screen_size             = (800, 800),
    scaling                 = None,
    center_on_map           = True,
    target_agent_heading_up = False,
)