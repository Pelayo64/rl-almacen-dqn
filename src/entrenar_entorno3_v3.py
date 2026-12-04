from __future__ import annotations

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from env import (
    DELIVERY_AREA,
    ENTORNOS,
    HEIGHT,
    MOVES,
    SHELVES,
    WIDTH,
    WarehouseEnv,
    can_pick,
    in_delivery,
    is_collision,
)
from recompensa_v3 import recompensa_2
from rutas import CURVAS, ruta_modelo


class SensoresEntorno3Wrapper(gym.ObservationWrapper):
    """Observación normalizada en [-1, 1] con señales geométricas para Entorno 3."""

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


def crear_entorno(num_entorno=3, max_steps=400, render_mode=None):
    base = WarehouseEnv(
        **ENTORNOS[num_entorno],
        recompensa=recompensa_2,
        max_steps=max_steps,
        render_mode=render_mode,
    )
    return SensoresEntorno3Wrapper(base)


def evaluar(modelo, n_episodios=100, seed_base=1000, max_steps=300):
    env_t = crear_entorno(num_entorno=3, max_steps=max_steps)
    exitos = recogidas = choques = entregas_fallidas = truncados = 0
    pasos_exito = []
    semillas_fallo = []

    for i in range(n_episodios):
        seed = seed_base + i
        obs, _ = env_t.reset(seed=seed)
        terminado = truncado = False
        recogio = False
        pasos = 0

        while not (terminado or truncado):
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, _, terminado, truncado, info = env_t.step(int(accion))
            if info.get("evento") == "recogida":
                recogio = True
            pasos += 1

        if recogio:
            recogidas += 1

        ev = info.get("evento", "")
        if ev == "entrega":
            exitos += 1
            pasos_exito.append(pasos)
        elif ev == "choque":
            choques += 1
            semillas_fallo.append((seed, "choque"))
        elif ev == "entrega_fallida":
            entregas_fallidas += 1
            semillas_fallo.append((seed, "entrega_fallida"))
        else:
            truncados += 1
            semillas_fallo.append((seed, "bucle"))

    env_t.close()
    media_pasos = float(np.mean(pasos_exito)) if pasos_exito else float("nan")
    return (
        exitos,
        recogidas,
        choques,
        entregas_fallidas,
        truncados,
        media_pasos,
        semillas_fallo,
    )


class ResumenYMejorModeloCallback(BaseCallback):
    def __init__(self, cada_pasos=50_000, ruta_mejor=ruta_modelo("dqn_entorno3_v3")):
        super().__init__()
        self.cada_pasos = cada_pasos
        self.ruta_mejor = ruta_mejor
        self.recompensas = []
        self.eval_pasos_x = []
        self.eval_tasa = []
        self.eval_pasos_med = []
        self._rew_actual = 0.0
        self.mejor_score = (-1, -1e9)

    def _on_step(self) -> bool:
        self._rew_actual += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.recompensas.append(self._rew_actual)
            self._rew_actual = 0.0

        if self.num_timesteps % self.cada_pasos == 0:
            ex, rec, ch, ef, tr, mp, _ = evaluar(
                self.model, n_episodios=100, seed_base=5000
            )
            tasa = float(ex)
            self.eval_pasos_x.append(self.num_timesteps)
            self.eval_tasa.append(tasa)
            self.eval_pasos_med.append(mp)

            marca = ""
            score = (ex, -mp if not np.isnan(mp) else -1e9)
            if score > self.mejor_score:
                self.mejor_score = score
                self.model.save(self.ruta_mejor)
                marca = "  <-- NUEVO MEJOR"

            print(
                f"Paso {self.num_timesteps:7d} | eps: {self.model.exploration_rate:.3f} | "
                f"Eval(100): {tasa:5.1f}% entrega ({rec:3d} recog, "
                f"{ch:2d} ch, {ef:2d} ef, {tr:2d} buc) | "
                f"Pasos med: {mp:5.1f}{marca}"
            )
        return True


def graficar(cb: ResumenYMejorModeloCallback, ruta=CURVAS / "curva_entorno3_v3.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    if len(cb.recompensas) >= 20:
        v = min(100, max(10, len(cb.recompensas) // 10))
        suave = np.convolve(cb.recompensas, np.ones(v) / v, mode="valid")
        ax1.plot(np.arange(v, len(cb.recompensas) + 1), suave, color="tab:blue")
    ax1.set_title("Retorno suavizado durante entrenamiento")
    ax1.set_xlabel("Episodio")
    ax1.set_ylabel("Retorno")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        cb.eval_pasos_x,
        cb.eval_tasa,
        marker="o",
        color="tab:green",
        label="% entregas",
    )
    ax2.set_title("Evaluación determinista en Entorno 3 (100 ep.)")
    ax2.set_xlabel("Pasos totales")
    ax2.set_ylabel("% entregas", color="tab:green")
    ax2.set_ylim(-5, 105)
    ax2.grid(True, alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        cb.eval_pasos_x,
        cb.eval_pasos_med,
        marker="s",
        linestyle="--",
        color="tab:orange",
        label="Pasos medios",
    )
    ax2_r.set_ylabel("Pasos medios", color="tab:orange")

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.show()


if __name__ == "__main__":
    # Fase 1: calentamiento en Entorno 2 (objetos fijos + drop)
    env_e2 = crear_entorno(num_entorno=2, max_steps=350)
    modelo = DQN(
        "MlpPolicy",
        env_e2,
        learning_rate=lambda prog: 3e-5 + 2.7e-4 * prog,
        buffer_size=300_000,
        learning_starts=5_000,
        batch_size=128,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        tau=0.01,
        target_update_interval=4,
        exploration_fraction=0.35,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [256, 256, 128]},
        verbose=0,
        seed=42,
    )

    cb = ResumenYMejorModeloCallback(cada_pasos=50_000)
    print("Fase 1/2: Calentamiento en Entorno 2 (200.000 pasos)...")
    modelo.learn(total_timesteps=200_000, callback=cb)
    env_e2.close()

    # Fase 2: entrenamiento principal en Entorno 3 (objetos aleatorios + drop)
    env_e3 = crear_entorno(num_entorno=3, max_steps=400)
    modelo.set_env(env_e3, force_reset=True)
    modelo.exploration_rate = 0.25
    modelo.exploration_initial_eps = 0.25
    modelo.exploration_final_eps = 0.03

    print("Fase 2/2: Entrenamiento en Entorno 3 (600.000 pasos adicionales)...")
    modelo.learn(
        total_timesteps=600_000,
        callback=cb,
        reset_num_timesteps=False,
    )
    env_e3.close()

    # Evaluación final sobre 200 episodios nuevos en Entorno 3
    mejor_modelo = DQN.load(ruta_modelo("dqn_entorno3_v3"))
    ex, rec, ch, ef, tr, mp, fallos = evaluar(
        mejor_modelo, n_episodios=200, seed_base=1000, max_steps=300
    )
    print(
        f"\nEvaluación FINAL Entorno 3 (200 episodios): "
        f"{ex}/200 entregas ({ex/2:.1f}%) | {rec}/200 recogidas ({rec/2:.1f}%) | "
        f"{ch} choques | {ef} entregas fallidas | {tr} bucles | pasos medios: {mp:.2f}"
    )
    if fallos:
        print(f"Primeros fallos (semilla, motivo): {fallos[:10]}")

    graficar(cb)