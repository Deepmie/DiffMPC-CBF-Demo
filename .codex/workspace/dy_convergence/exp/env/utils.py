import cv2
import numpy as np
from numpy import ndarray
from metadrive import MetaDriveEnv
from .transitor import EnvTransitor
from pygame.surface import Surface

def mark_cbf_vehicles(frame: ndarray, env: MetaDriveEnv, transitor: EnvTransitor):
    renderer = env.top_down_renderer
    traffic = getattr(transitor, '_traffic', None)
    if renderer is None or traffic is None:
        return frame
    
    canvas: Surface = renderer._frame_canvas
    field = renderer.screen_canvas.get_size()
    if renderer.center_on_map:
        origin = (canvas.get_size()[0] / 2, canvas.get_size()[1] / 2)
    else:
        cam = renderer.position or renderer.current_track_agent.position
        origin = canvas.pos2pix(*cam)
    
    off = (origin[0] - field[0] / 2, origin[1] - field[1] / 2)

    colors = [(220, 40, 40), (30, 90, 220), (20, 150, 60)]
    img = np.ascontiguousarray(frame)
    chosen = transitor._traffic[:int(transitor._nobs)]
    for j, v in enumerate(chosen):
        px, py = canvas.pos2pix(float(v.position[0]), float(v.position[1]))
        x, y = int(px - off[0]), int(py - off[1])
        color = colors[j % len(colors)]
        radius = canvas.pix(0.5 * max(float(v.LENGTH), float(v.WIDTH))) + 6
        cv2.circle(img, (x, y), radius, color, 2, cv2.LINE_AA)
        cv2.putText(img, f'veh{j}', (x + radius, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return img