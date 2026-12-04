# Aprendizaje por refuerzo en un almacén: recogida y entrega con DQN

**Práctica 3 · Sesión 2 · Reinforcement Learning — 4.º iMAT (curso 2026–2027) · Grupo 7**

Un robot móvil circular se mueve por un almacén continuo de 10 × 10 m con tres estanterías y una zona de entrega. Tiene que aprender, mediante **Deep Q-Networks (DQN)**, a recoger objetos de las estanterías y llevarlos a la zona de entrega sin chocar y en el menor número de pasos.

El problema se plantea en tres entornos de dificultad creciente:

| Entorno | Objetos | Acciones | El episodio termina con éxito… |
|:-:|---|:-:|---|
| **E1 · Recoger** | Fijos | 5 (↑ ↓ ← → coger) | al coger un objeto |
| **E2 · Recoger y entregar** | Fijos | 6 (+ soltar) | al soltar un objeto en la zona de entrega |
| **E3 · Generalizar** | Aleatorios en cada episodio | 6 | al soltar un objeto en la zona de entrega |

En los tres, el episodio termina con fracaso si el agente choca con una pared o una estantería (o, en E2 y E3, si suelta el objeto fuera de la zona) y se trunca al llegar al máximo de pasos.

<p align="center">
  <img src="resultados/politicas/trayectorias_entorno3_v3.png" width="560" alt="Trayectorias del agente en el Entorno 3">
</p>

---

## Resultados

Evaluación final con la política *greedy* sobre **200 episodios por entorno** (semillas 1000–1199, máximo 300 pasos):

| Métrica | E1 · Recogida | E2 · Entrega | E3 · Entrega (DQN v2) | E3 · Entrega (DQN v3, mejora) |
|---|:-:|:-:|:-:|:-:|
| **Tasa de éxito** | **100 %** (200/200) | **100 %** (200/200) | **99,5 %** (199/200) | **100 %** (200/200) |
| Pasos medios¹ | 12,18 | 38,17 | 35,98 | 35,51 |
| Choques | 0 | 0 | 0 | 0 |
| Entregas fallidas | — | 0 | 0 | 0 |
| Sin completar | 0 | 0 | 1 | 0 |

¹ Solo episodios con éxito.

Además, la política del Entorno 3 resuelve también el Entorno 2 (objetos fijos): 99/100 entregas con v2 y 100/100 con v3 (`src/comparar_e2_e3.py`).

### Evolución en el Entorno 3

Generalizar a objetos en posiciones aleatorias fue lo más difícil. Iteraciones probadas:

| Versión | Entradas / red | Entrenamiento | Éxito |
|---|---|---|:-:|
| *Zero-shot*: modelo E2 aplicado a E3 | 23 / [128, 128] | 0 pasos extra | 47,5 % |
| *Fine-tuning* E2 → E3 (2 rondas) | 23 / [128, 128] | +400.000 pasos | 95,0 % |
| **DQN v2**, entrenado desde cero en E3 | 26 / [256, 256] | 450.000 pasos | **99,5 %** |
| **DQN v3**, currículum E2 → E3 + sensores de estanterías | 30 / [256, 256, 128] | 200k (E2) + 600k (E3) | **100 %** |

La **v2** es la versión definitiva presentada en la memoria y en la presentación. La **v3** es una mejora posterior (apartado 10.4 del cuaderno) que elimina el único episodio fallido.

---

## Metodología

### Algoritmo

DQN de [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (`MlpPolicy`) con *experience replay*, red objetivo con actualización suave (τ = 0,01), learning rate decreciente y ε-greedy con decaimiento lineal. Durante el entrenamiento se hace una validación determinista periódica y se guarda solo el **mejor checkpoint** (más éxitos y, a igualdad, menos pasos medios).

### Ingeniería de la observación

La observación original del entorno tiene 11 componentes (posiciones en bruto). Cada entorno usa un `gym.ObservationWrapper` que la transforma en variables normalizadas en [−1, 1], más fáciles de aprender para la red:

| Entorno | Nº de variables | Contenido |
|:-:|:-:|---|
| E1 | 18 | posición (2) · posición relativa de los 3 objetos (6) · distancia mínima (1) · *puede coger* (1) · sensores de colisión a 1 y 2 pasos (8) |
| E2 | 23 | E1 + *lleva objeto* (1) + dirección y distancia a la zona de entrega (3) + *puede soltar* (1) |
| E3 v2 | 26 | E2 + **objetivo activo** (3): Δx, Δy y distancia al objeto más cercano o a la zona de entrega, según la fase |
| E3 v3 | 30 | E3 v2 + *en zona de entrega* (1) + bloqueo lateral por cada estantería (3) |

### Recompensa

Recompensa densa que depende de la fase (sin objeto / con objeto):

| Evento | E1 | E2 – E3 |
|---|:-:|:-:|
| Recogida | +10 | +10 |
| Entrega correcta | — | +25 |
| Choque | −15 | −15 |
| Entrega fallida | — | −15 |
| Acción sin efecto | −0,25 | −0,25 |
| Movimiento | −0,08 + 0,25·Δd | −0,08 + 0,30·Δd |

Δd = d(antes) − d(después) es el acercamiento al objetivo de la fase: el objeto más cercano si el agente no lleva nada y la zona de entrega si lo lleva. El coste por paso premia las trayectorias cortas.

### Hiperparámetros de los modelos definitivos

| Parámetro | E1 | E2 | E3 (v2) | E3 (v3) |
|---|:-:|:-:|:-:|:-:|
| Capas ocultas | 128 · 128 | 128 · 128 | 256 · 256 | 256 · 256 · 128 |
| Pasos totales | 120.000 | 300.000 | 450.000 | 200.000 (E2) + 600.000 (E3) |
| Learning rate | 3e−4 → 5e−5 | 3e−4 → 5e−5 | 3e−4 → 2e−5 | 3e−4 → 3e−5 |
| Replay buffer | 80.000 | 120.000 | 200.000 | 300.000 |
| Batch size | 64 | 64 | 128 | 128 |
| Validación cada | 10.000 | 20.000 | 25.000 | 50.000 |

Comunes: γ = 0,99 · τ = 0,01 · `train_freq` = 4 · `seed` = 42.

---

## Estructura del repositorio

```
.
├── src/                              Código principal
│   ├── env.py                        Entorno WarehouseEnv (proporcionado por el profesor, sin modificar)
│   ├── recompensa.py                 Recompensas: recompensa (E1) y recompensa_2 (E2 y E3)
│   ├── recompensa_v3.py              Variante de recompensa_2 usada en la mejora v3 del E3
│   ├── rutas.py                      Rutas de modelos/ y resultados/
│   ├── entrenar_entorno1.py          Entrenamiento DQN · Entorno 1
│   ├── entrenar_entorno2.py          Entrenamiento DQN · Entorno 2
│   ├── entrenar_entorno3.py          Entrenamiento DQN v2 · Entorno 3 (versión definitiva)
│   ├── entrenar_entorno3_v3.py       Entrenamiento DQN v3 · Entorno 3 (mejora: currículum E2 → E3)
│   ├── evaluar_y_visualizar.py       Evaluación, animaciones y gráficos de los modelos guardados
│   └── comparar_e2_e3.py             Evalúa el modelo del E3 en el E2
├── experimentos/
│   └── entrenar_entorno3_finetune.py Experimento intermedio: fine-tuning del modelo E2 en E3
├── modelos/                          Modelos entrenados (.zip de Stable-Baselines3)
│   ├── dqn_entorno1.zip
│   ├── dqn_entorno2.zip
│   ├── dqn_entorno3.zip              DQN v2 (26 variables)
│   ├── dqn_entorno3_v3.zip           DQN v3 (30 variables)
│   └── experimentos/                 Modelos de versiones intermedias
├── resultados/
│   ├── curvas/                       Curvas de entrenamiento y validación
│   └── politicas/                    Mapas de política, trayectorias y comparativa
├── docs/
│   ├── enunciado/                    Enunciado de la práctica
│   ├── memorias/                     Memorias técnicas por entorno y cuaderno de laboratorio
│   ├── presentacion/                 Presentación final
│   └── demo/                         Vídeo de demostración (Entorno 3, v3)
├── requirements.txt
└── README.md
```

---

## Instalación

Requiere Python 3.12.

```bash
git clone <url-del-repositorio>
cd P3S2_RL_IMAT_2627
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Todos los comandos se ejecutan **desde la raíz del repositorio**. Los modelos se leen y se guardan en `modelos/` y las figuras en `resultados/`.

### Evaluar los modelos ya entrenados

```bash
# Evaluación numérica de los tres entornos (200 episodios cada uno)
python src/evaluar_y_visualizar.py --entorno todos

# Evaluación + mapas de política, trayectorias y comparativa
python src/evaluar_y_visualizar.py --entorno todos --graficos

# Ver al agente en acción (ventana animada)
python src/evaluar_y_visualizar.py --entorno 3 --render

# Usar el modelo mejorado (v3) en el Entorno 3
python src/evaluar_y_visualizar.py --entorno 3 --e3 v3 --graficos

# Modelo del Entorno 3 evaluado en el Entorno 2
python src/comparar_e2_e3.py
python src/comparar_e2_e3.py --e3 v3
```

Opciones de `evaluar_y_visualizar.py`: `--entorno {1,2,3,todos}`, `--episodios N`, `--render`, `--graficos`, `--seed-mapa SEED` y `--e3 {v2,v3}`.

### Volver a entrenar

```bash
python src/entrenar_entorno1.py      # ~120k pasos
python src/entrenar_entorno2.py      # ~300k pasos
python src/entrenar_entorno3.py      # ~450k pasos (DQN v2)
python src/entrenar_entorno3_v3.py   # ~800k pasos (DQN v3, currículum)
```

Cada script muestra la validación periódica por consola, guarda el mejor modelo en `modelos/` (**sobrescribe el modelo entregado**), hace una evaluación final sobre 200 episodios y guarda la curva de aprendizaje en `resultados/curvas/`. Los de E1, E2 y E3 v2 muestran después algunos episodios en una ventana.

---

## Visualizaciones

| Entorno 1: mapa de acciones y valor V(s) | Entorno 2: política en las dos fases |
|:-:|:-:|
| ![Mapa E1](resultados/politicas/mapa_entorno1.png) | ![Mapa E2](resultados/politicas/mapa_entorno2.png) |

| Curva de entrenamiento E2 | Curva de entrenamiento E3 (v2) |
|:-:|:-:|
| ![Curva E2](resultados/curvas/curva_entorno2.png) | ![Curva E3](resultados/curvas/curva_entorno3.png) |

Vídeo de demostración: [`docs/demo/demo_entorno3_v3.mp4`](docs/demo/demo_entorno3_v3.mp4).

## Documentación

- [Enunciado](docs/enunciado/P3S2_RL_IMAT_2627.pdf)
- Memorias técnicas: [Entorno 1](docs/memorias/Memoria_Entorno1.pdf) · [Entorno 2](docs/memorias/Memoria_Entorno2.pdf) · [Entorno 3](docs/memorias/Memoria_Entorno3.pdf)
- [Cuaderno de laboratorio](docs/memorias/Cuaderno_de_laboratorio.docx) y [apartado 10.4: mejora del Entorno 3](docs/memorias/Apartado_10_4_Mejora_Entorno3.docx)
- [Presentación](docs/presentacion/Presentacion_Practica_3_RL_Grupo_7.pptx)

<sub>Nota: en <code>docs/memorias/</code> el documento de referencia es el <b>cuaderno de laboratorio</b>. Las memorias técnicas de cada entorno explican también el desarrollo, pero eran sobre todo documentos internos para coordinarnos entre nosotros y seguir el avance del proyecto.</sub>
