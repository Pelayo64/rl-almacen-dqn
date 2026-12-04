"""
================================================================================
MENÚ DE USO · evaluar_y_visualizar.py
================================================================================

1. EVALUACIÓN COMPLETA + TODOS LOS GRÁFICOS (mapas, trayectorias y comparativa):
   python src/evaluar_y_visualizar.py --entorno todos --graficos

2. SOLO EVALUACIÓN NUMÉRICA (sin abrir ventanas ni generar imágenes):
   python src/evaluar_y_visualizar.py --entorno todos
   python src/evaluar_y_visualizar.py --entorno 3 --episodios 500

3. GRÁFICOS INDIVIDUALES POR ENTORNO:
   - Entorno 1 (mapa de acciones + mapa de calor de valor V(s)):
     python src/evaluar_y_visualizar.py --entorno 1 --graficos
   - Entorno 2 (mapa de acciones Fase 1 recogida + Fase 2 entrega):
     python src/evaluar_y_visualizar.py --entorno 2 --graficos
   - Entorno 3 (4 trayectorias aleatorias + mapa de política para una semilla):
     python src/evaluar_y_visualizar.py --entorno 3 --graficos
     python src/evaluar_y_visualizar.py --entorno 3 --graficos --seed-mapa 204

4. VISUALIZACIONES EN VIVO (animación en ventana):
   python src/evaluar_y_visualizar.py --entorno 1 --render
   python src/evaluar_y_visualizar.py --entorno 2 --render
   python src/evaluar_y_visualizar.py --entorno 3 --render
   python src/evaluar_y_visualizar.py --entorno todos --render

5. MODO COMPLETO (evaluación + animación en vivo + todos los gráficos):
   python src/evaluar_y_visualizar.py --entorno todos --render --graficos

6. ENTORNO 3 CON EL MODELO MEJORADO (DQN v3 curricular, 30 variables):
   python src/evaluar_y_visualizar.py --entorno 3 --e3 v3 --graficos

Los modelos se leen de modelos/ y las figuras se guardan en resultados/politicas/.
================================================================================
"""

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium import spaces
from matplotlib.patches import Circle
from stable_baselines3 import DQN

from env import (
    DELIVERY_AREA,
    ENTORNOS,
    FIXED_OBJECTS,
    HEIGHT,
    MOVES,
    SHELVES,
    WIDTH,
    WarehouseEnv,
    can_pick,
    draw_environment,
    in_delivery,
    is_collision,
)
from recompensa import recompensa, recompensa_2
from rutas import POLITICAS, ruta_modelo

# Rutas por defecto de los mejores modelos guardados (carpeta modelos/)
RUTAS_MODELOS = {
    1: ruta_modelo("dqn_entorno1"),
    2: ruta_modelo("dqn_entorno2"),
    3: ruta_modelo("dqn_entorno3"),  # DQN v2 (26 variables), versión de la presentación
}
RUTA_MODELO_E3_V3 = ruta_modelo("dqn_entorno3_v3")  # mejora curricular (30 variables)

# Versión del Entorno 3 a usar: "v2" (definitiva) o "v3" (mejora). Se fija con --e3.
VERSION_E3 = "v2"


# =============================================================================
# 1. WRAPPERS (autocontenidos para no disparar entrenamientos al importar)
# =============================================================================
class SensoresEntorno1Wrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(18,), dtype=np.float32)

    def observation(self, obs):
        x, y = float(obs[0]), float(obs[1])
        objetos = obs[2:8].reshape(3, 2)
        rel = (objetos - np.array([x, y])) / np.array([WIDTH, HEIGHT])
        min_dist = float(
            np.min(np.linalg.norm(objetos - np.array([x, y]), axis=1))
        ) / float(np.hypot(WIDTH, HEIGHT))
        puede_coger = (
            1.0
            if any(can_pick((x, y), (float(px), float(py))) for px, py in objetos)
            else 0.0
        )
        choque_1 = [
            1.0 if is_collision(x + dx, y + dy) else 0.0 for dx, dy in MOVES.values()
        ]
        choque_2 = [
            1.0 if is_collision(x + 2 * dx, y + 2 * dy) else 0.0
            for dx, dy in MOVES.values()
        ]
        return np.array(
            [
                x / WIDTH,
                y / HEIGHT,
                *rel.flatten(),
                min_dist,
                puede_coger,
                *choque_1,
                *choque_2,
            ],
            dtype=np.float32,
        )


class SensoresEntorno2Wrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(23,), dtype=np.float32)

    def observation(self, obs):
        x, y = float(obs[0]), float(obs[1])
        diag = float(np.hypot(WIDTH, HEIGHT))
        lleva_objeto = bool(obs[8] > 0.5)

        objetos = obs[2:8].reshape(3, 2)
        rel_obj = (objetos - np.array([x, y])) / np.array([WIDTH, HEIGHT])
        min_dist_obj = (
            float(np.min(np.linalg.norm(objetos - np.array([x, y]), axis=1))) / diag
        )
        puede_coger = (
            1.0
            if (
                not lleva_objeto
                and any(can_pick((x, y), (float(px), float(py))) for px, py in objetos)
            )
            else 0.0
        )

        dx_d, dy_d, dw_d, dh_d = DELIVERY_AREA
        cx = float(np.clip(x, dx_d, dx_d + dw_d))
        cy = float(np.clip(y, dy_d, dy_d + dh_d))
        rel_entrega = [(cx - x) / WIDTH, (cy - y) / HEIGHT]
        dist_entrega = float(np.hypot(cx - x, cy - y)) / diag
        puede_soltar = 1.0 if (lleva_objeto and in_delivery(x, y)) else 0.0

        choque_1 = [
            1.0 if is_collision(x + dx, y + dy) else 0.0 for dx, dy in MOVES.values()
        ]
        choque_2 = [
            1.0 if is_collision(x + 2 * dx, y + 2 * dy) else 0.0
            for dx, dy in MOVES.values()
        ]
        return np.array(
            [
                x / WIDTH,
                y / HEIGHT,
                float(lleva_objeto),
                *rel_obj.flatten(),
                min_dist_obj,
                puede_coger,
                *rel_entrega,
                dist_entrega,
                puede_soltar,
                *choque_1,
                *choque_2,
            ],
            dtype=np.float32,
        )

class SensoresEntorno3Wrapper(gym.ObservationWrapper):
    """Mejora DQN v3 del Entorno 3: 30 variables (añade en_zona y bloqueo por estanterías)."""

    def __init__(self, env):
        super().__init__(env)
        # 2 (pos) + 1 (lleva_obj) + 6 (dx, dy 3 obj) + 1 (dist min obj) + 1 (puede_coger)
        # + 2 (dx, dy entrega) + 1 (dist entrega) + 1 (en_zona_entrega) + 1 (puede_soltar)
        # + 2 (dx, dy obj activo) + 1 (dist obj activo)
        # + 4 (choque 1 paso) + 4 (choque 2 pasos) + 3 (bloqueo lateral por estantería) = 29
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(30,), dtype=np.float32
        )

    def observation(self, obs):
        x, y = float(obs[0]), float(obs[1])
        diag = float(np.hypot(WIDTH, HEIGHT))
        lleva_objeto = bool(obs[8] > 0.5)

        # Objetos
        objetos = obs[2:8].reshape(3, 2)
        diffs_obj = objetos - np.array([x, y])
        dists_obj = np.linalg.norm(diffs_obj, axis=1)
        idx_cercano = int(np.argmin(dists_obj))

        rel_obj = diffs_obj / np.array([WIDTH, HEIGHT])
        min_dist_obj = float(dists_obj[idx_cercano]) / diag
        puede_coger = (
            1.0
            if (
                not lleva_objeto
                and any(can_pick((x, y), (float(px), float(py))) for px, py in objetos)
            )
            else 0.0
        )

        # Zona de entrega: [2.5, 7.5] x [9.0, 10.0]
        dx_d, dy_d, dw_d, dh_d = DELIVERY_AREA
        cx = float(np.clip(x, dx_d, dx_d + dw_d))
        cy = float(np.clip(y, dy_d, dy_d + dh_d))
        rel_entrega = [(cx - x) / WIDTH, (cy - y) / HEIGHT]
        dist_entrega = float(np.hypot(cx - x, cy - y)) / diag
        en_zona = 1.0 if in_delivery(x, y) else 0.0
        puede_soltar = 1.0 if (lleva_objeto and in_delivery(x, y)) else 0.0

        # Objetivo activo según fase
        if lleva_objeto:
            rel_activo = rel_entrega
            dist_activo = dist_entrega
        else:
            rel_activo = [
                float(rel_obj[idx_cercano, 0]),
                float(rel_obj[idx_cercano, 1]),
            ]
            dist_activo = min_dist_obj

        # Colisiones a 1 y 2 pasos
        choque_1 = [
            1.0 if is_collision(x + dx, y + dy) else 0.0 for dx, dy in MOVES.values()
        ]
        choque_2 = [
            1.0 if is_collision(x + 2 * dx, y + 2 * dy) else 0.0
            for dx, dy in MOVES.values()
        ]

        # Bloqueo lateral si el agente está a la altura de una estantería (con margen)
        bloqueo_estanterias = []
        for sx, sy, sw, sh in SHELVES:
            a_la_altura = (sy - 0.35) <= y <= (sy + sh + 0.35)
            centro_x = sx + 0.5 * sw
            bloqueo_estanterias.append(
                float(np.clip((centro_x - x) / (WIDTH * 0.5), -1.0, 1.0))
                if a_la_altura
                else 0.0
            )

        return np.array(
            [
                x / WIDTH,
                y / HEIGHT,
                float(lleva_objeto),
                *rel_obj.flatten(),
                min_dist_obj,
                puede_coger,
                *rel_entrega,
                dist_entrega,
                en_zona,
                puede_soltar,
                *rel_activo,
                dist_activo,
                *choque_1,
                *choque_2,
                *bloqueo_estanterias,
            ],
            dtype=np.float32,
        )

class SensoresEntorno3V2Wrapper(gym.ObservationWrapper):
    """Versión definitiva DQN v2 del Entorno 3: 26 variables (objetivo activo explícito)."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(26,), dtype=np.float32)

    def observation(self, obs):
        x, y = float(obs[0]), float(obs[1])
        diag = float(np.hypot(WIDTH, HEIGHT))
        lleva_objeto = bool(obs[8] > 0.5)

        objetos = obs[2:8].reshape(3, 2)
        diffs_obj = objetos - np.array([x, y])
        dists_obj = np.linalg.norm(diffs_obj, axis=1)
        idx_cercano = int(np.argmin(dists_obj))

        rel_obj = diffs_obj / np.array([WIDTH, HEIGHT])
        min_dist_obj = float(dists_obj[idx_cercano]) / diag
        puede_coger = (
            1.0
            if (
                not lleva_objeto
                and any(can_pick((x, y), (float(px), float(py))) for px, py in objetos)
            )
            else 0.0
        )

        dx_d, dy_d, dw_d, dh_d = DELIVERY_AREA
        cx = float(np.clip(x, dx_d, dx_d + dw_d))
        cy = float(np.clip(y, dy_d, dy_d + dh_d))
        rel_entrega = [(cx - x) / WIDTH, (cy - y) / HEIGHT]
        dist_entrega = float(np.hypot(cx - x, cy - y)) / diag
        puede_soltar = 1.0 if (lleva_objeto and in_delivery(x, y)) else 0.0

        if lleva_objeto:
            rel_activo = rel_entrega
            dist_activo = dist_entrega
        else:
            rel_activo = [
                float(rel_obj[idx_cercano, 0]),
                float(rel_obj[idx_cercano, 1]),
            ]
            dist_activo = min_dist_obj

        choque_1 = [
            1.0 if is_collision(x + dx, y + dy) else 0.0 for dx, dy in MOVES.values()
        ]
        choque_2 = [
            1.0 if is_collision(x + 2 * dx, y + 2 * dy) else 0.0
            for dx, dy in MOVES.values()
        ]
        return np.array(
            [
                x / WIDTH,
                y / HEIGHT,
                float(lleva_objeto),
                *rel_obj.flatten(),
                min_dist_obj,
                puede_coger,
                *rel_entrega,
                dist_entrega,
                puede_soltar,
                *rel_activo,
                dist_activo,
                *choque_1,
                *choque_2,
            ],
            dtype=np.float32,
        )


def crear_entorno(num_entorno: int, max_steps: int = 300, render_mode=None):
    fn_rew = recompensa if num_entorno == 1 else recompensa_2
    base = WarehouseEnv(
        **ENTORNOS[num_entorno],
        recompensa=fn_rew,
        max_steps=max_steps,
        render_mode=render_mode,
    )
    wrappers = {
        1: SensoresEntorno1Wrapper,
        2: SensoresEntorno2Wrapper,
        3: SensoresEntorno3Wrapper if VERSION_E3 == "v3" else SensoresEntorno3V2Wrapper,
    }
    return wrappers[num_entorno](base)


def cargar_modelo(num_entorno: int) -> DQN:
    ruta = RUTA_MODELO_E3_V3 if (num_entorno == 3 and VERSION_E3 == "v3") else RUTAS_MODELOS[num_entorno]
    if not Path(f"{ruta}.zip").exists() and not Path(ruta).exists():
        raise FileNotFoundError(
            f"No se encontró el modelo '{ruta}.zip' para el Entorno {num_entorno}."
        )
    return DQN.load(ruta)


# =============================================================================
# 2. EVALUACIÓN CUANTITATIVA Y VISUALIZACIÓN EN VIVO
# =============================================================================
def evaluar_entorno(num_entorno: int, modelo: DQN, n_episodios: int = 200, seed_base: int = 1000):
    env = crear_entorno(num_entorno, max_steps=300)
    evento_objetivo = "recogida" if num_entorno == 1 else "entrega"
    exitos = choques = ef = bucles = 0
    pasos_exito = []

    for i in range(n_episodios):
        obs, _ = env.reset(seed=seed_base + i)
        terminado = truncado = False
        pasos = 0
        while not (terminado or truncado):
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, _, terminado, truncado, info = env.step(accion)
            pasos += 1
        ev = info["evento"]
        if ev == evento_objetivo:
            exitos += 1
            pasos_exito.append(pasos)
        elif ev == "choque":
            choques += 1
        elif ev == "entrega_fallida":
            ef += 1
        else:
            bucles += 1
    env.close()

    tasa = 100.0 * exitos / n_episodios
    media = float(np.mean(pasos_exito)) if pasos_exito else float("nan")
    print(
        f"[Entorno {num_entorno}] {exitos}/{n_episodios} éxitos ({tasa:.1f}%) | "
        f"choques: {choques} | ent. fallidas: {ef} | bucles: {bucles} | "
        f"pasos medios: {media:.2f}"
    )
    return {"tasa": tasa, "pasos": pasos_exito}


def renderizar_episodios(num_entorno: int, modelo: DQN, semillas=(200, 201, 202)):
    env = crear_entorno(num_entorno, max_steps=250, render_mode="human")
    for seed in semillas:
        obs, _ = env.reset(seed=seed)
        terminado = truncado = False
        pasos = 0
        while not (terminado or truncado):
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, _, terminado, truncado, info = env.step(accion)
            env.render()
            pasos += 1
        print(f"  Render E{num_entorno} (seed={seed}): '{info['evento']}' en {pasos} pasos.")
    env.close()


# =============================================================================
# 3. MAPAS DE CALOR DE ACCIONES Y VALOR Q (ENTORNOS 1 Y 2)
# =============================================================================
def _evaluar_rejilla(wrapper, modelo: DQN, lleva_objeto: bool = False, paso: float = 0.2, objetos=FIXED_OBJECTS):
    xs = np.arange(0.1, WIDTH, paso)
    ys = np.arange(0.1, HEIGHT, paso)
    acciones = np.full((len(ys), len(xs)), np.nan)
    valores_v = np.full((len(ys), len(xs)), np.nan)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            if is_collision(float(x), float(y)):
                continue
            raw = np.zeros(11, dtype=np.float32)
            raw[0:2] = (x, y)
            for k, obj in enumerate(objetos):
                raw[2 + 2 * k : 4 + 2 * k] = (x, y) if (lleva_objeto and k == 0) else obj
            raw[8] = 1.0 if lleva_objeto else 0.0

            obs_w = wrapper.observation(raw)
            obs_t, _ = modelo.policy.obs_to_tensor(obs_w)
            with torch.no_grad():
                q_vals = modelo.q_net(obs_t).cpu().numpy()[0]
            acciones[iy, ix] = int(np.argmax(q_vals))
            valores_v[iy, ix] = float(np.max(q_vals))

    return xs, ys, acciones, valores_v


def _dibujar_mapa_acciones(ax, xs, ys, acciones, titulo: str, n_acciones: int = 6, objetos=FIXED_OBJECTS):
    # Colores discretos: 0=Arriba, 1=Abajo, 2=Izquierda, 3=Derecha, 4=Coger, 5=Soltar
    colores = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#b07aa1"][:n_acciones]
    etiquetas = ["Arriba", "Abajo", "Izquierda", "Derecha", "Coger", "Soltar"][:n_acciones]
    cmap = mcolors.ListedColormap(colores)
    cmap.set_bad(color="#f0f0f0")
    norm = mcolors.BoundaryNorm(np.arange(-0.5, n_acciones + 0.5, 1.0), cmap.N)

    ax.imshow(
        acciones,
        origin="lower",
        extent=[0, WIDTH, 0, HEIGHT],
        cmap=cmap,
        norm=norm,
        alpha=0.72,
        interpolation="nearest",
        zorder=1,
    )
    draw_environment(ax)
    for obj in objetos:
        ax.add_patch(Circle(obj, 0.22, facecolor="royalblue", edgecolor="navy", zorder=5))

    # Campo de flechas submuestreado para lectura clara
    salto = 3
    u = np.zeros_like(acciones)
    v = np.zeros_like(acciones)
    u[acciones == 2] = -1.0
    u[acciones == 3] = 1.0
    v[acciones == 0] = 1.0
    v[acciones == 1] = -1.0
    X, Y = np.meshgrid(xs[::salto], ys[::salto])
    ax.quiver(
        X, Y, u[::salto, ::salto], v[::salto, ::salto],
        color="black", alpha=0.65, scale=28, width=0.004, zorder=4
    )

    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    parches = [mpatches.Patch(color=c, label=lbl, alpha=0.8) for c, lbl in zip(colores, etiquetas)]
    ax.legend(handles=parches, loc="upper right", fontsize=7.5, framealpha=0.9)


def graficar_entorno1(modelo: DQN, ruta=POLITICAS / "mapa_entorno1.png"):
    env = crear_entorno(1)
    xs, ys, acciones, valores_v = _evaluar_rejilla(env, modelo, lleva_objeto=False)
    env.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    _dibujar_mapa_acciones(ax1, xs, ys, acciones, "Entorno 1 · Mapa de política (acción óptima)", n_acciones=5)

    im = ax2.imshow(
        valores_v,
        origin="lower",
        extent=[0, WIDTH, 0, HEIGHT],
        cmap="viridis",
        alpha=0.85,
        zorder=1,
    )
    draw_environment(ax2)
    for obj in FIXED_OBJECTS:
        ax2.add_patch(Circle(obj, 0.22, facecolor="royalblue", edgecolor="white", zorder=5))
    ax2.set_title("Entorno 1 · Mapa de calor de valor V(s) = max Q(s, a)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Valor Q máximo")

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Gráfico guardado: {ruta}")
    plt.show()


def graficar_entorno2(modelo: DQN, ruta=POLITICAS / "mapa_entorno2.png"):
    env = crear_entorno(2)
    xs, ys, acc_sin, _ = _evaluar_rejilla(env, modelo, lleva_objeto=False)
    _, _, acc_con, _ = _evaluar_rejilla(env, modelo, lleva_objeto=True)
    env.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    _dibujar_mapa_acciones(ax1, xs, ys, acc_sin, "Entorno 2 · Fase 1 (sin objeto: recogida)", n_acciones=6)
    _dibujar_mapa_acciones(ax2, xs, ys, acc_con, "Entorno 2 · Fase 2 (con objeto: entrega)", n_acciones=6)

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Gráfico guardado: {ruta}")
    plt.show()


def graficar_mapa_entorno3(modelo: DQN, seed: int = 200):
    env = crear_entorno(3)
    env.reset(seed=seed)
    objetos_seed = list(env.unwrapped.objects)

    xs, ys, acc_sin, _ = _evaluar_rejilla(env, modelo, lleva_objeto=False, objetos=objetos_seed)
    _, _, acc_con, _ = _evaluar_rejilla(env, modelo, lleva_objeto=True, objetos=objetos_seed)
    env.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    _dibujar_mapa_acciones(
        ax1, xs, ys, acc_sin, f"Entorno 3 (seed={seed}) · Fase 1 (recogida)", n_acciones=6, objetos=objetos_seed
    )
    _dibujar_mapa_acciones(
        ax2, xs, ys, acc_con, f"Entorno 3 (seed={seed}) · Fase 2 (entrega)", n_acciones=6, objetos=objetos_seed
    )

    sufijo = "_v3" if VERSION_E3 == "v3" else ""
    ruta = POLITICAS / f"mapa_entorno3{sufijo}_seed{seed}.png"
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Gráfico guardado: {ruta}")
    plt.show()


# =============================================================================
# 4. TRAYECTORIAS ALEATORIAS (ENTORNO 3) Y COMPARATIVA GLOBAL
# =============================================================================
def graficar_entorno3(modelo: DQN, semillas=(200, 201, 202, 204), ruta=None):
    if ruta is None:
        sufijo = "_v3" if VERSION_E3 == "v3" else ""
        ruta = POLITICAS / f"trayectorias_entorno3{sufijo}.png"
    env = crear_entorno(3, max_steps=250)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10))

    for ax, seed in zip(axes.flat, semillas):
        obs, _ = env.reset(seed=seed)
        objs_iniciales = list(env.unwrapped.objects)
        pos_fase1 = [env.unwrapped.agent_pos]
        pos_fase2 = []
        punto_recogida = None

        terminado = truncado = False
        while not (terminado or truncado):
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, _, terminado, truncado, info = env.step(accion)
            pos = env.unwrapped.agent_pos
            if info["evento"] == "recogida":
                punto_recogida = pos
                pos_fase2.append(pos)
            elif env.unwrapped.agent_has_object or punto_recogida is not None:
                pos_fase2.append(pos)
            else:
                pos_fase1.append(pos)

        draw_environment(ax)
        for obj in objs_iniciales:
            ax.add_patch(Circle(obj, 0.22, facecolor="royalblue", edgecolor="navy", zorder=4))

        p1 = np.array(pos_fase1)
        ax.plot(p1[:, 0], p1[:, 1], color="darkorange", linewidth=2.2, label="Fase 1 (sin objeto)", zorder=5)
        ax.scatter(p1[0, 0], p1[0, 1], color="black", s=50, marker="o", label="Inicio", zorder=6)

        if pos_fase2:
            p2 = np.array(pos_fase2)
            ax.plot(p2[:, 0], p2[:, 1], color="crimson", linewidth=2.2, label="Fase 2 (con objeto)", zorder=5)
            ax.scatter(p2[-1, 0], p2[-1, 1], color="green", s=70, marker="*", label="Entrega", zorder=7)
        if punto_recogida is not None:
            ax.scatter(punto_recogida[0], punto_recogida[1], color="gold", edgecolor="black", s=65, marker="D", label="Recogida", zorder=7)

        ax.set_title(f"Entorno 3 · seed={seed} ({info['evento']} en {env.unwrapped.steps} pasos)", fontsize=10, fontweight="bold")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    env.close()
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Gráfico guardado: {ruta}")
    plt.show()


def graficar_comparativa(resultados: dict, ruta=POLITICAS / "comparativa_entornos.png"):
    entornos = sorted(resultados.keys())
    etiquetas = [f"Entorno {e}" for e in entornos]
    tasas = [resultados[e]["tasa"] for e in entornos]
    datos_pasos = [resultados[e]["pasos"] for e in entornos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    barras = ax1.bar(etiquetas, tasas, color=["#4e79a7", "#59a14f", "#f28e2b"], width=0.5)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("% de éxito (200 episodios)")
    ax1.set_title("Tasa de éxito por entorno", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    for b, t in zip(barras, tasas):
        ax1.text(b.get_x() + b.get_width() / 2, t + 2, f"{t:.1f}%", ha="center", fontweight="bold")

    ax2.boxplot(datos_pasos, tick_labels=etiquetas, patch_artist=True)
    ax2.set_ylabel("Pasos por episodio exitoso")
    ax2.set_title("Distribución de eficiencia (pasos)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Gráfico guardado: {ruta}")
    plt.show()


# =============================================================================
# 5. CLI PRINCIPAL
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Evaluación y visualización de los 3 entornos WarehouseEnv.")
    parser.add_argument("--entorno", choices=["1", "2", "3", "todos"], default="todos")
    parser.add_argument("--episodios", type=int, default=200, help="Episodios para evaluación cuantitativa.")
    parser.add_argument("--render", action="store_true", help="Mostrar animaciones en vivo.")
    parser.add_argument("--graficos", action="store_true", help="Generar y guardar gráficos de política/trayectorias.")
    parser.add_argument("--seed-mapa", type=int, default=200, help="Semilla para el mapa de política del Entorno 3.")
    parser.add_argument(
        "--e3", choices=["v2", "v3"], default="v2",
        help="Modelo del Entorno 3: v2 (definitivo, 26 variables) o v3 (mejora curricular, 30 variables).",
    )
    args = parser.parse_args()

    global VERSION_E3
    VERSION_E3 = args.e3

    lista = [1, 2, 3] if args.entorno == "todos" else [int(args.entorno)]
    resultados = {}

    for e in lista:
        modelo = cargar_modelo(e)
        resultados[e] = evaluar_entorno(e, modelo, n_episodios=args.episodios)
        if args.render:
            renderizar_episodios(e, modelo)
        if args.graficos:
            if e == 1:
                graficar_entorno1(modelo)
            elif e == 2:
                graficar_entorno2(modelo)
            elif e == 3:
                graficar_entorno3(modelo)
                graficar_mapa_entorno3(modelo, seed=args.seed_mapa)

    if args.graficos and len(resultados) > 1:
        graficar_comparativa(resultados)


if __name__ == "__main__":
    main()