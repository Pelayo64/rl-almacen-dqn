"""Diseño de la recompensa (Práctica 3 · Sesión 2 · RL IMAT).

El entorno llama a ``recompensa`` en cada paso, después de aplicar la acción, y
devuelve lo que esta función calcule como ``reward`` de ``env.step``. Lo que
decidáis aquí define la tarea que el agente aprende de verdad: comprobad que,
en cada entorno, maximizar el retorno coincide con lo que queréis (coger un
objeto, o entregarlo en la zona, sin chocar y en el menor número de pasos).

Seguramente necesitéis una recompensa distinta en cada entorno. Podéis
programar varias funciones con esta misma firma y pasar la que toque al crear
el entorno: ``WarehouseEnv(**ENTORNOS[2], recompensa=mi_recompensa_2)``.

Si necesitáis la geometría del almacén, importadla de ``env`` (``SHELVES``,
``DELIVERY_AREA``, ``FIXED_OBJECTS``, ``WIDTH``, ``HEIGHT``...).
"""

from __future__ import annotations
import numpy as np
from env import MOVES, can_pick, is_collision, DELIVERY_AREA


def _dist_objeto_mas_cercano(obs) -> float:
    agente = obs[0:2]
    objetos = obs[2:8].reshape(3, 2)
    return float(np.min(np.linalg.norm(objetos - agente, axis=1)))

def _dist_zona_entrega(obs) -> float:
    x, y = float(obs[0]), float(obs[1])
    dx, dy, dw, dh = DELIVERY_AREA
    cx = float(np.clip(x, dx, dx + dw))
    cy = float(np.clip(y, dy, dy + dh))
    return float(np.hypot(x - cx, y - cy))


def recompensa(obs, accion, nueva_obs, evento):
    """Recompensa de una transición.

    Args:
        obs (np.ndarray): observación de 11 componentes antes de la acción.
        accion (int): acción elegida (0-3 moverse, 4 coger, 5 soltar).
        nueva_obs (np.ndarray): observación después de la acción.
        evento (str): lo que ha pasado, uno de ``env.EVENTOS``:
            ``"movimiento"``, ``"choque"``, ``"recogida"``, ``"entrega"``,
            ``"entrega_fallida"`` o ``"sin_efecto"``.

    Returns:
        float: recompensa de la transición.
    """
    # ============================================================
    # START CODE HERE

    if evento == "recogida":
            return 10.0
    if evento == "choque":
        return -15.0
    if evento == "sin_efecto":
        return -0.25

    d_antes = _dist_objeto_mas_cercano(obs)
    d_despues = _dist_objeto_mas_cercano(nueva_obs)
    return -0.08 + 0.25 * (d_antes - d_despues)
    # ============================================================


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

    # Movimiento: shaping dependiente de la fase (obs[8] = agent_has_object)
    if obs[8] == 0.0:
        d_antes = _dist_objeto_mas_cercano(obs)
        d_despues = _dist_objeto_mas_cercano(nueva_obs)
    else:
        d_antes = _dist_zona_entrega(obs)
        d_despues = _dist_zona_entrega(nueva_obs)

    return -0.08 + 0.30 * (d_antes - d_despues)





