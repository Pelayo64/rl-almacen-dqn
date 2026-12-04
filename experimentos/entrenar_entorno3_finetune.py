"""Experimento intermedio (no definitivo): fine-tuning del modelo del Entorno 2
sobre el Entorno 3 (zero-shot 47,5 % -> 92 % -> 95 %). La versión definitiva es
``src/entrenar_entorno3.py``.

Ejecutar desde la raíz: ``python experimentos/entrenar_entorno3_finetune.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule, LinearSchedule
from env import ENTORNOS, WarehouseEnv
from entrenar_entorno2 import SensoresEntorno2Wrapper
from recompensa import recompensa_2
from rutas import CURVAS, ruta_modelo


def crear_entorno(max_steps=400, render_mode=None):
    base = WarehouseEnv(
        **ENTORNOS[3],
        recompensa=recompensa_2,
        max_steps=max_steps,
        render_mode=render_mode,
    )
    return SensoresEntorno2Wrapper(base)


def evaluar(modelo, n_episodios=50, seed_base=1000, max_steps=300):
    env_t = crear_entorno(max_steps=max_steps)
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
            obs, _, terminado, truncado, info = env_t.step(accion)
            if info["evento"] == "recogida":
                recogio = True
            pasos += 1

        if recogio:
            recogidas += 1

        ev = info["evento"]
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
    def __init__(self, cada_pasos=20_000, ruta_mejor=ruta_modelo("experimentos/dqn_entorno3_finetune")):
        super().__init__()
        self.cada_pasos = cada_pasos
        self.ruta_mejor = ruta_mejor
        self.recompensas = []
        self.eval_pasos_x = []
        self.eval_tasa = []
        self.eval_tasa_rec = []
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
                self.model, n_episodios=50, seed_base=5000
            )
            tasa = 100.0 * ex / 50.0
            tasa_rec = 100.0 * rec / 50.0
            self.eval_pasos_x.append(self.num_timesteps)
            self.eval_tasa.append(tasa)
            self.eval_tasa_rec.append(tasa_rec)
            self.eval_pasos_med.append(mp)

            marca = ""
            score = (ex, -mp if not np.isnan(mp) else -1e9)
            if score > self.mejor_score:
                self.mejor_score = score
                self.model.save(self.ruta_mejor)
                marca = "  <-- NUEVO MEJOR"

            print(
                f"Paso {self.num_timesteps:6d} | eps: {self.model.exploration_rate:.2f} | "
                f"Eval(50): {tasa:5.1f}% entrega ({tasa_rec:5.1f}% recog., "
                f"{ch:2d} ch, {ef:2d} ef, {tr:2d} buc) | "
                f"Pasos med: {mp:4.1f}{marca}"
            )
        return True


def graficar(
    cb: ResumenYMejorModeloCallback,
    tasa_zero_shot: float,
    ruta=CURVAS / "experimentos" / "curva_entorno3_finetune.png",
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    if len(cb.recompensas) >= 20:
        v = min(50, len(cb.recompensas) // 5)
        suave = np.convolve(cb.recompensas, np.ones(v) / v, mode="valid")
        ax1.plot(np.arange(v, len(cb.recompensas) + 1), suave, color="tab:blue")
    ax1.set_title("Recompensa media durante fine-tuning (Entorno 3)")
    ax1.set_xlabel("Episodio")
    ax1.set_ylabel("Retorno")
    ax1.grid(True, alpha=0.3)

    ax2.axhline(
        tasa_zero_shot,
        color="gray",
        linestyle="-.",
        alpha=0.8,
        label=f"Zero-shot E2 ({tasa_zero_shot:.1f}%)",
    )
    ax2.plot(
        cb.eval_pasos_x,
        cb.eval_tasa,
        marker="o",
        color="tab:green",
        label="% entregas",
    )
    ax2.plot(
        cb.eval_pasos_x,
        cb.eval_tasa_rec,
        marker="^",
        linestyle=":",
        color="tab:blue",
        label="% recogidas",
    )
    ax2.set_title("Evaluación determinista (50 ep. · Entorno 3)")
    ax2.set_xlabel("Pasos de fine-tuning")
    ax2.set_ylabel("% éxito", color="tab:green")
    ax2.set_ylim(-5, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8)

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
    # 1. Evaluación ZERO-SHOT del modelo del Entorno 2 en el Entorno 3
    env = crear_entorno(max_steps=400)
    # Primera ronda: partir del modelo del Entorno 2
    # modelo = DQN.load(ruta_modelo("dqn_entorno2"), env=env)

    ####

    modelo = DQN.load(ruta_modelo("experimentos/dqn_entorno3_finetune"), env=env)

    modelo.learning_rate = lambda progreso: 1e-5 + 5e-5 * progreso  # 6e-5 -> 1e-5
    modelo.lr_schedule = FloatSchedule(modelo.learning_rate)
    modelo.exploration_initial_eps = 0.20
    modelo.exploration_final_eps = 0.02
    modelo.exploration_fraction = 0.40
    modelo.exploration_schedule = LinearSchedule(
        modelo.exploration_initial_eps,
        modelo.exploration_final_eps,
        modelo.exploration_fraction,
    )
    modelo.learning_starts = 2_000

    ####

    ex0, rec0, ch0, ef0, tr0, mp0, _ = evaluar(
        modelo, n_episodios=200, seed_base=1000
    )
    tasa_zero_shot = ex0 / 2.0
    print(
        f"Evaluación ZERO-SHOT (modelo E2 en E3, 200 episodios): "
        f"{ex0}/200 entregas ({tasa_zero_shot:.1f}%) | "
        f"{rec0}/200 recogidas ({rec0/2:.1f}%) | "
        f"{ch0} choques | {ef0} entregas fallidas | {tr0} bucles | "
        f"pasos medios: {mp0:.2f}\n"
    )

    # 2. Configuración del fine-tuning (LR suave + exploración moderada)
    # modelo.learning_rate = lambda progreso: 2e-5 + 1.3e-4 * progreso  # 1.5e-4 -> 2e-5
    # modelo.lr_schedule = get_schedule_fn(modelo.learning_rate)
    # modelo.exploration_initial_eps = 0.40
    # modelo.exploration_final_eps = 0.05
    # modelo.exploration_fraction = 0.45
    # modelo.exploration_schedule = get_linear_fn(
    #     modelo.exploration_initial_eps,
    #     modelo.exploration_final_eps,
    #     modelo.exploration_fraction,
    # )
    # modelo.learning_starts = 2_000

    cb = ResumenYMejorModeloCallback(cada_pasos=20_000)
    print("Iniciando fine-tuning DQN en Entorno 3 (200.000 pasos)...")
    modelo.learn(total_timesteps=200_000, callback=cb, reset_num_timesteps=True)
    env.close()

    # 3. Evaluación FINAL exigente sobre los mismos 200 episodios nuevos
    mejor_modelo = DQN.load(ruta_modelo("experimentos/dqn_entorno3_finetune"))
    ex, rec, ch, ef, tr, mp, fallos = evaluar(
        mejor_modelo, n_episodios=200, seed_base=1000
    )
    print(
        f"\nEvaluación FINAL mejor modelo (200 episodios): "
        f"{ex}/200 entregas ({ex/2:.1f}%) | {rec}/200 recogidas ({rec/2:.1f}%) | "
        f"{ch} choques | {ef} entregas fallidas | {tr} bucles | pasos medios: {mp:.2f}"
    )
    if fallos:
        print(f"Semillas con fallo (máx. 5): {fallos[:5]}")

    # 4. Gráfica final con línea base zero-shot
    graficar(cb, tasa_zero_shot=tasa_zero_shot)

    # 5. Visualización: 5 semillas nuevas + el primer fallo si existiera
    semillas_vis = [200, 201, 202, 203, 204]
    if fallos:
        semillas_vis.append(fallos[0][0])

    env_vis = crear_entorno(max_steps=250, render_mode="human")
    for idx, seed in enumerate(semillas_vis, 1):
        obs, _ = env_vis.reset(seed=seed)
        terminado = truncado = False
        pasos = 0
        while not (terminado or truncado):
            accion, _ = mejor_modelo.predict(obs, deterministic=True)
            obs, _, terminado, truncado, info = env_vis.step(accion)
            env_vis.render()
            pasos += 1
        print(
            f"Visualización {idx} (seed={seed}): '{info['evento']}' en {pasos} pasos."
        )
    env_vis.close()

