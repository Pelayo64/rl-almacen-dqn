
from __future__ import annotations
import numpy as np
from env import MOVES, can_pick, is_collision, DELIVERY_AREA


def _dist_a_punto(x: float, y: float, px: float, py: float) -> float:
    return float(np.hypot(x - px, y - py))


def _dist_a_entrega_desde(x: float, y: float) -> float:
    dx, dy, dw, dh = DELIVERY_AREA
    cx = float(np.clip(x, dx, dx + dw))
    cy = float(np.clip(y, dy, dy + dh))
    return float(np.hypot(x - cx, y - cy))


def recompensa_2(obs, accion, nueva_obs, evento):
    if evento == "entrega":
        return 25.0
    if evento == "recogida":
        return 10.0
    if evento == "choque":
        return -15.0
    if evento == "entrega_fallida":
        return -15.0
    if evento == "sin_efecto":
        return -0.25

    x1, y1 = float(obs[0]), float(obs[1])
    x2, y2 = float(nueva_obs[0]), float(nueva_obs[1])

    if obs[8] < 0.5:
        objs1 = obs[2:8].reshape(3, 2)
        dists1 = np.linalg.norm(objs1 - np.array([x1, y1]), axis=1)
        idx = int(np.argmin(dists1))
        ox, oy = float(objs1[idx, 0]), float(objs1[idx, 1])
        d_antes = _dist_a_punto(x1, y1, ox, oy)
        d_despues = _dist_a_punto(x2, y2, ox, oy)
    else:
        d_antes = _dist_a_entrega_desde(x1, y1)
        d_despues = _dist_a_entrega_desde(x2, y2)

    return -0.06 + 0.30 * (d_antes - d_despues)