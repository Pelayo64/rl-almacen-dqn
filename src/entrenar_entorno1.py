import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from env import ENTORNOS, HEIGHT, MOVES, WIDTH, WarehouseEnv, can_pick, is_collision
from recompensa import recompensa
from rutas import CURVAS, ruta_modelo


class SensoresEntorno1Wrapper(gym.ObservationWrapper):
    """Observación suave de 18 variables: posición, los 3 objetos relativos, recogida y colisiones."""

    def __init__(self, env):
        super().__init__(env)
        # 2 (pos) + 6 (dx, dy de los 3 objetos) + 1 (dist min) + 1 (can_pick) + 4 (choque 1) + 4 (choque 2)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(18,), dtype=np.float32
        )

    def observation(self, obs):
        x, y = float(obs[0]), float(obs[1])
        objetos = obs[2:8].reshape(3, 2)
        rel = (objetos - np.array([x, y])) / np.array([WIDTH, HEIGHT])
        min_dist = float(np.min(np.linalg.norm(objetos - np.array([x, y]), axis=1))) / np.hypot(WIDTH, HEIGHT)

        puede_coger = 1.0 if any(can_pick((x, y), (float(px), float(py))) for px, py in objetos) else 0.0
        choque_1 = [1.0 if is_collision(x + dx, y + dy) else 0.0 for dx, dy in MOVES.values()]
        choque_2 = [1.0 if is_collision(x + 2 * dx, y + 2 * dy) else 0.0 for dx, dy in MOVES.values()]

        return np.array(
            [x / WIDTH, y / HEIGHT, *rel.flatten(), min_dist, puede_coger, *choque_1, *choque_2],
            dtype=np.float32,
        )


def crear_entorno(max_steps=300, render_mode=None):
    base = WarehouseEnv(
        **ENTORNOS[1], recompensa=recompensa, max_steps=max_steps, render_mode=render_mode
    )
    return SensoresEntorno1Wrapper(base)


def evaluar(modelo, n_episodios=50, seed_base=1000, max_steps=200):
    env_t = crear_entorno(max_steps=max_steps)
    exitos = choques = truncados = 0
    pasos_exito = []
    semillas_fallo = []

    for i in range(n_episodios):
        seed = seed_base + i
        obs, _ = env_t.reset(seed=seed)
        terminado = truncado = False
        pasos = 0
        while not (terminado or truncado):
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, _, terminado, truncado, info = env_t.step(accion)
            pasos += 1
        if info["evento"] == "recogida":
            exitos += 1
            pasos_exito.append(pasos)
        elif info["evento"] == "choque":
            choques += 1
            semillas_fallo.append((seed, "choque"))
        else:
            truncados += 1
            semillas_fallo.append((seed, "bucle"))

    env_t.close()
    media_pasos = float(np.mean(pasos_exito)) if pasos_exito else float("nan")
    return exitos, choques, truncados, media_pasos, semillas_fallo


class ResumenYMejorModeloCallback(BaseCallback):
    def __init__(self, cada_pasos=10_000, ruta_mejor=ruta_modelo("dqn_entorno1")):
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
            ex, ch, tr, mp, _ = evaluar(self.model, n_episodios=50, seed_base=5000)
            tasa = 100.0 * ex / 50.0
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
                f"Paso {self.num_timesteps:6d} | eps: {self.model.exploration_rate:.2f} | "
                f"Eval(50): {tasa:5.1f}% éxito ({ch:2d} choques, {tr:2d} bucles) | "
                f"Pasos med: {mp:4.1f}{marca}"
            )
        return True


def graficar(cb: ResumenYMejorModeloCallback, ruta=CURVAS / "curva_entorno1.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    if len(cb.recompensas) >= 20:
        v = min(50, len(cb.recompensas) // 5)
        suave = np.convolve(cb.recompensas, np.ones(v) / v, mode="valid")
        ax1.plot(np.arange(v, len(cb.recompensas) + 1), suave, color="tab:blue")
    ax1.set_title("Recompensa media durante entrenamiento")
    ax1.set_xlabel("Episodio")
    ax1.set_ylabel("Retorno")
    ax1.grid(True, alpha=0.3)

    ax2.plot(cb.eval_pasos_x, cb.eval_tasa, marker="o", color="tab:green", label="% éxito")
    ax2.set_title("Evaluación determinista (50 ep.)")
    ax2.set_xlabel("Pasos de entrenamiento")
    ax2.set_ylabel("% recogidas", color="tab:green")
    ax2.set_ylim(-5, 105)
    ax2.grid(True, alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(cb.eval_pasos_x, cb.eval_pasos_med, marker="s", linestyle="--", color="tab:orange", label="Pasos medios")
    ax2_r.set_ylabel("Pasos medios", color="tab:orange")

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.show()


# 1. Entrenamiento con LR decreciente y actualización suave (Polyak)
env = crear_entorno(max_steps=300)
modelo = DQN(
    "MlpPolicy",
    env,
    learning_rate=lambda progreso: 5e-5 + 2.5e-4 * progreso,  # 3e-4 -> 5e-5
    buffer_size=80_000,
    learning_starts=2_000,
    batch_size=64,
    gamma=0.99,
    train_freq=4,
    gradient_steps=1,
    tau=0.01,
    target_update_interval=4,
    exploration_fraction=0.4,
    exploration_final_eps=0.05,
    policy_kwargs={"net_arch": [128, 128]},
    verbose=0,
    seed=42,
)

cb = ResumenYMejorModeloCallback(cada_pasos=10_000)
print("Entrenando DQN v3 en Entorno 1 (120.000 pasos)...")
modelo.learn(total_timesteps=120_000, callback=cb)
env.close()

# 2. Evaluación final exigente sobre 200 episodios nuevos
mejor_modelo = DQN.load(ruta_modelo("dqn_entorno1"))
ex, ch, tr, mp, fallos = evaluar(mejor_modelo, n_episodios=200, seed_base=1000)
print(
    f"\nEvaluación FINAL mejor modelo (200 episodios): "
    f"{ex}/200 éxitos ({ex/2:.1f}%) | {ch} choques | {tr} bucles | pasos medios: {mp:.2f}"
)
if fallos:
    print(f"Semillas con fallo (máx. 5): {fallos[:5]}")

# 3. Gráfica final
graficar(cb)

# 4. Visualización: las 5 semillas de antes + el primer fallo si existiera
semillas_vis = [200, 201, 202, 203, 204]
if fallos:
    semillas_vis.append(fallos[0][0])

env_vis = crear_entorno(max_steps=150, render_mode="human")
for idx, seed in enumerate(semillas_vis, 1):
    obs, _ = env_vis.reset(seed=seed)
    terminado = truncado = False
    pasos = 0
    while not (terminado or truncado):
        accion, _ = mejor_modelo.predict(obs, deterministic=True)
        obs, _, terminado, truncado, info = env_vis.step(accion)
        env_vis.render()
        pasos += 1
    print(f"Visualización {idx} (seed={seed}): '{info['evento']}' en {pasos} pasos.")
env_vis.close()