"""Rutas del proyecto, independientes del directorio desde el que se ejecute."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"
CURVAS = RAIZ / "resultados" / "curvas"
POLITICAS = RAIZ / "resultados" / "politicas"

for _d in (MODELOS, MODELOS / "experimentos", CURVAS / "experimentos", POLITICAS):
    _d.mkdir(parents=True, exist_ok=True)


def ruta_modelo(nombre: str) -> str:
    """Ruta (sin extensión .zip) de un modelo dentro de ``modelos/``."""
    return str(MODELOS / nombre)
