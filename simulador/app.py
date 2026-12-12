# Simulador Interactivo Paso a Paso — Q-Learning Tabular (Grupo 3 · C6 / E4)
# Responsable: Persona 5 (Allison Jaramillo)
#
# Interfaz responsiva en Streamlit que consume directamente `AgenteQLearning`,
# `iteracion_de_valores` (`src/modelo_propio.py`) y la fábrica de entornos
# offline (`datos/entornos.py`), SIN duplicar lógica matemática de Q-Learning.

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import streamlit as st

# Resolver la raíz del repositorio independientemente del directorio de arranque.
RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

from datos.entornos import (  # noqa: E402
    CONFIG_EJEMPLO_3X3,
    Cuadricula3x3,
    crear_entorno,
    obtener_metadatos_entorno,
)
from src.modelo_propio import (  # noqa: E402
    AgenteQLearning,
    iteracion_de_valores,
)

# ---------------------------------------------------------------------------
# Estilos CSS 100 % offline para responsividad, densidad y legibilidad
# ---------------------------------------------------------------------------

CSS_RESPONSIVO_OFFLINE = """
<style>
/* Ocultar herramientas nativas no deseadas de Streamlit (Deploy, Print, Record, Menú 3 puntos, Footer) */
#MainMenu,
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stToolbarActions"],
[data-testid="stDecoration"],
footer {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Eliminar todos los hipervínculos / anclas en títulos, subtítulos y markdown */
a.header-anchor,
[data-testid="stHeaderActionElements"],
h1 a, h2 a, h3 a, h4 a, h5 a, h6 a,
.stMarkdown a[href^="#"] {
    display: none !important;
    pointer-events: none !important;
}

/* Contenedor principal más aprovechado y adaptable hasta tamaños mínimos */
.block-container {
    padding-top: 2.4rem !important;
    padding-bottom: 1.8rem !important;
    padding-left: clamp(0.75rem, 2.2vw, 2.2rem) !important;
    padding-right: clamp(0.75rem, 2.2vw, 2.2rem) !important;
    max-width: 1520px;
    overflow-x: clip;
}

/* Encabezado compacto con tipografía fluida */
.sim-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem 1rem;
    padding: 0.75rem 1rem;
    border-radius: 0.75rem;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
    margin-bottom: 0.75rem;
}
.sim-header h1 {
    margin: 0 !important;
    padding: 0 !important;
    font-size: clamp(1.18rem, 2.1vw, 1.75rem) !important;
    line-height: 1.2 !important;
}
.sim-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}
.sim-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(148, 163, 184, 0.14);
    white-space: nowrap;
}
.sim-badge-ok {
    border-color: rgba(22, 163, 74, 0.45);
    background: rgba(22, 163, 74, 0.16);
}
.sim-badge-warn {
    border-color: rgba(217, 119, 6, 0.50);
    background: rgba(217, 119, 6, 0.16);
}
.sim-badge-err {
    border-color: rgba(220, 38, 38, 0.50);
    background: rgba(220, 38, 38, 0.16);
}
.sim-badge-info {
    border-color: rgba(37, 99, 235, 0.45);
    background: rgba(37, 99, 235, 0.16);
}

/* Rejilla CSS responsiva para tarjetas KPI (se adapta sola de 5 cols -> 3 -> 2 -> 1) */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.6rem;
    margin-bottom: 0.85rem;
}
.kpi-card {
    padding: 0.65rem 0.85rem;
    border-radius: 0.65rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: rgba(148, 163, 184, 0.08);
    min-width: 0;
}
.kpi-label {
    font-size: 0.74rem;
    opacity: 0.80;
    margin-bottom: 0.15rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-value {
    font-size: clamp(1.05rem, 1.7vw, 1.45rem);
    font-weight: 700;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.73rem;
    opacity: 0.78;
    margin-top: 0.18rem;
}

/* Tarjeta compacta de detalle de episodio / transición */
.detail-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.42rem;
    margin: 0.45rem 0 0.55rem 0;
}
.detail-item {
    padding: 0.42rem 0.55rem;
    border-radius: 0.5rem;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.07);
    min-width: 0;
}
.detail-item .d-lbl {
    font-size: 0.70rem;
    opacity: 0.76;
    display: block;
}
.detail-item .d-val {
    font-size: 0.88rem;
    font-weight: 600;
    word-break: break-word;
}

/* Barra de pestañas desplazable horizontalmente en pantallas angostas */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    overflow-x: auto;
    overflow-y: hidden;
    flex-wrap: nowrap;
    scrollbar-width: thin;
    padding-bottom: 0.2rem;
}
.stTabs [data-baseweb="tab"] {
    white-space: nowrap;
    padding: 0.42rem 0.78rem !important;
    font-size: clamp(0.78rem, 1.05vw, 0.90rem) !important;
    border-radius: 0.45rem 0.45rem 0 0;
}

/* Botones compactos sin saltos feos */
.stButton > button {
    padding: 0.36rem 0.55rem !important;
    font-size: 0.84rem !important;
    min-height: 2.2rem !important;
    border-radius: 0.5rem !important;
}

/* Sidebar más compacta */
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.85rem !important;
    padding-left: 0.9rem !important;
    padding-right: 0.9rem !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-size: 0.98rem !important;
    margin-top: 0.55rem !important;
    margin-bottom: 0.3rem !important;
}

/* Envoltura segura de columnas en cualquier ancho (evita recortes con sidebar abierta) */
[data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important;
    gap: 0.5rem !important;
    align-items: stretch;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    min-width: 0 !important;
}

/* Espaciador de alineación para botones junto a slider en escritorio */
.ep-btn-spacer {
    height: 1.45rem;
}

/* Breakpoint portátil con sidebar abierta o pantalla dividida (<= 1320px) */
@media (max-width: 1320px) {
    .ep-btn-spacer {
        display: none;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: min(175px, 100%) !important;
        flex: 1 1 175px !important;
    }
}

/* Breakpoint tablet / ventana angosta (<= 900px) */
@media (max-width: 900px) {
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: min(210px, 100%) !important;
        flex: 1 1 210px !important;
    }
}

/* Breakpoint pantallas pequeñas / ventana mínima (<= 640px) */
@media (max-width: 640px) {
    .block-container {
        padding-top: 3.5rem !important;
        padding-left: 0.55rem !important;
        padding-right: 0.55rem !important;
    }
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .detail-grid {
        grid-template-columns: 1fr;
    }
    .sim-header {
        padding: 0.6rem 0.75rem;
    }
}

/* Protección contra desbordamiento horizontal en pantallas muy angostas (>= 320px) */
@media (max-width: 400px) {
    .kpi-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""

# ---------------------------------------------------------------------------
# Constantes de configuración, etiquetas y presets de C2 / C5 / Defensa
# ---------------------------------------------------------------------------

OPCIONES_ENTORNO: Dict[str, str] = {
    "cuadricula_3x3": "Cuadrícula 3×3 (Ejemplo C2)",
    "cliff_walking": "CliffWalking-v0 (4×12)",
    "frozen_lake": "FrozenLake-v1 (4×4 / 8×8)",
    "taxi": "Taxi-v3 (5×5 · 500 estados)",
}

DEFAULTS_POR_ENTORNO: Dict[str, Dict[str, Any]] = {
    "cuadricula_3x3": {
        "alpha": 0.50,
        "gamma": 0.90,
        "epsilon": 0.20,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9800,
        "tipo_decaimiento": "exponencial",
        "desempate": "primero",
        "episodios": 200,
        "max_pasos_episodio": 50,
        "episodios_eval": 5,
        "random_state": 42,
        "valor_inicial_q": 0.0,
        "is_slippery": False,
        "map_name": "4x4",
    },
    "cliff_walking": {
        "alpha": 0.50,
        "gamma": 0.99,
        "epsilon": 0.10,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9900,
        "tipo_decaimiento": "ninguno",
        "desempate": "primero",
        "episodios": 500,
        "max_pasos_episodio": 200,
        "episodios_eval": 1,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "is_slippery": False,
        "map_name": "4x4",
    },
    "frozen_lake": {
        "alpha": 0.10,
        "gamma": 0.99,
        "epsilon": 1.00,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9990,
        "tipo_decaimiento": "exponencial",
        "desempate": "aleatorio",
        "episodios": 1500,
        "max_pasos_episodio": 100,
        "episodios_eval": 100,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "is_slippery": False,
        "map_name": "4x4",
    },
    "taxi": {
        "alpha": 0.50,
        "gamma": 0.99,
        "epsilon": 0.10,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9950,
        "tipo_decaimiento": "ninguno",
        "desempate": "primero",
        "episodios": 1500,
        "max_pasos_episodio": 200,
        "episodios_eval": 20,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "is_slippery": False,
        "map_name": "4x4",
    },
}

PRESETS_ESCENARIOS: Dict[str, Optional[Dict[str, Any]]] = {
    "Personalizado": None,
    "C2 · Cuadrícula 3×3 (convergencia base)": {
        "entorno": "cuadricula_3x3",
        "alpha": 0.50,
        "gamma": 0.90,
        "epsilon": 0.20,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9800,
        "tipo_decaimiento": "exponencial",
        "desempate": "primero",
        "episodios": 200,
        "max_pasos_episodio": 50,
        "episodios_eval": 5,
        "random_state": 42,
        "valor_inicial_q": 0.0,
        "nota": "Convergencia en Cuadricula3x3 hacia la ruta óptima de 4 pasos (retorno +7,0).",
    },
    "Exp. 1 · CliffWalking ruta óptima vs. caídas (off-policy)": {
        "entorno": "cliff_walking",
        "alpha": 0.50,
        "gamma": 0.99,
        "epsilon": 0.10,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9900,
        "tipo_decaimiento": "ninguno",
        "desempate": "primero",
        "episodios": 500,
        "max_pasos_episodio": 200,
        "episodios_eval": 1,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "Q-Learning aprende el borde óptimo (-13, 13 pasos) aunque caiga al acantilado mientras entrena.",
    },
    "Exp. 2 · Alpha alto inestable en FrozenLake estocástico": {
        "entorno": "frozen_lake",
        "is_slippery": True,
        "map_name": "4x4",
        "alpha": 0.90,
        "gamma": 0.99,
        "epsilon": 1.00,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9990,
        "tipo_decaimiento": "exponencial",
        "desempate": "aleatorio",
        "episodios": 2000,
        "max_pasos_episodio": 100,
        "episodios_eval": 100,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "Predicción: con α=0,9 en entorno estocástico, cada resbalón sobrescribe Q y degrada la política.",
    },
    "Exp. 2 · Agente miope (γ=0,10) en FrozenLake estocástico": {
        "entorno": "frozen_lake",
        "is_slippery": True,
        "map_name": "4x4",
        "alpha": 0.10,
        "gamma": 0.10,
        "epsilon": 1.00,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9990,
        "tipo_decaimiento": "exponencial",
        "desempate": "aleatorio",
        "episodios": 2000,
        "max_pasos_episodio": 100,
        "episodios_eval": 100,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "Predicción: con γ=0,10 la recompensa lejana (+1) casi no se propaga al inicio y cae el éxito.",
    },
    "Exp. 3 · Decaimiento exponencial de ε en CliffWalking": {
        "entorno": "cliff_walking",
        "alpha": 0.50,
        "gamma": 0.99,
        "epsilon": 0.30,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9900,
        "tipo_decaimiento": "exponencial",
        "desempate": "primero",
        "episodios": 500,
        "max_pasos_episodio": 200,
        "episodios_eval": 1,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "Predicción: reduce el costo de caídas acercando la curva a -13 sin alterar la política óptima.",
    },
    "Exp. 4 · Taxi-v3 (3000 parámetros · proyección 5×5)": {
        "entorno": "taxi",
        "alpha": 0.50,
        "gamma": 0.99,
        "epsilon": 0.10,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9950,
        "tipo_decaimiento": "ninguno",
        "desempate": "primero",
        "episodios": 1500,
        "max_pasos_episodio": 200,
        "episodios_eval": 20,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "500 estados × 6 acciones = 3000 parámetros; proyecta el mapa 5×5 por (pasajero, destino).",
    },
    "Exp. 5 · FrozenLake estocástico (ruta conservadora vs. VI)": {
        "entorno": "frozen_lake",
        "is_slippery": True,
        "map_name": "4x4",
        "alpha": 0.10,
        "gamma": 0.99,
        "epsilon": 1.00,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9990,
        "tipo_decaimiento": "exponencial",
        "desempate": "aleatorio",
        "episodios": 3000,
        "max_pasos_episodio": 100,
        "episodios_eval": 100,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "Predicción: el deslizamiento baja el éxito (~70 %) y genera acciones conservadoras lejos de hoyos.",
    },
    "Defensa · Inicialización optimista (Q₀=+5, ε=0) en 3×3": {
        "entorno": "cuadricula_3x3",
        "alpha": 0.50,
        "gamma": 0.90,
        "epsilon": 0.00,
        "epsilon_min": 0.00,
        "epsilon_decay": 1.0000,
        "tipo_decaimiento": "ninguno",
        "desempate": "primero",
        "episodios": 150,
        "max_pasos_episodio": 50,
        "episodios_eval": 5,
        "random_state": 42,
        "valor_inicial_q": 5.0,
        "nota": "Predicción: incluso con ε=0, iniciar Q=+5 obliga a explorar al decepcionarse con r=-1.",
    },
    "Defensa · Sesgo de desempate 'primero' en FrozenLake det.": {
        "entorno": "frozen_lake",
        "is_slippery": False,
        "map_name": "4x4",
        "alpha": 0.50,
        "gamma": 0.99,
        "epsilon": 0.05,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.9950,
        "tipo_decaimiento": "ninguno",
        "desempate": "primero",
        "episodios": 300,
        "max_pasos_episodio": 100,
        "episodios_eval": 20,
        "random_state": 0,
        "valor_inicial_q": 0.0,
        "nota": "Predicción: con recompensas dispersas (0) y desempate='primero', acción 0 (←) estanca al agente.",
    },
}

PARADAS_TAXI = [
    ("R (Rojo · 0,0)", (0, 0), "#dc2626"),
    ("G (Verde · 0,4)", (0, 4), "#16a34a"),
    ("Y (Amarillo · 4,0)", (4, 0), "#ca8a04"),
    ("B (Azul · 4,3)", (4, 3), "#2563eb"),
]
UBICACIONES_PASAJERO_TAXI = [
    "0 · En R (0,0)",
    "1 · En G (0,4)",
    "2 · En Y (4,0)",
    "3 · En B (4,3)",
    "4 · A bordo del taxi",
]
DESTINOS_TAXI = [
    "0 · R (0,0)",
    "1 · G (0,4)",
    "2 · Y (4,0)",
    "3 · B (4,3)",
]


# ---------------------------------------------------------------------------
# Utilidades puras de entorno, Taxi-v3 y ejecución del modelo propio
# ---------------------------------------------------------------------------


def recomendar_frecuencia_historial(episodios: int) -> int:
    # Calcula una frecuencia segura de captura de historial para equilibrar detalle y RAM.
    if episodios <= 300:
        return 1
    if episodios <= 600:
        return 5
    if episodios <= 1200:
        return 10
    if episodios <= 2500:
        return 25
    return 50


def construir_kwargs_entorno(cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    # Mapea la configuración de la interfaz a los argumentos exactos de crear_entorno().
    clave = cfg["entorno"]
    if clave == "frozen_lake":
        return "frozen_lake", {
            "is_slippery": bool(cfg.get("is_slippery", False)),
            "map_name": str(cfg.get("map_name", "4x4")),
        }
    if clave == "cuadricula_3x3":
        return "cuadricula_3x3", {
            "recompensa_paso": float(cfg.get("recompensa_paso", -1.0)),
            "recompensa_meta": float(cfg.get("recompensa_meta", 10.0)),
            "recompensa_trampa": float(cfg.get("recompensa_trampa", -10.0)),
            "es_estocastico": bool(cfg.get("es_estocastico_3x3", False)),
            "prob_exito": float(cfg.get("prob_exito_3x3", 1.0)),
            "estados_obstaculo": tuple(cfg.get("obstaculos_3x3", ())),
            "max_pasos": int(cfg.get("max_pasos_episodio", 50)),
        }
    return clave, {}


@st.cache_resource
def _obtener_env_taxi_auxiliar() -> Any:
    # Instancia liviana de solo lectura para invocar encode/decode y leer paredes de Taxi-v3.
    return crear_entorno("taxi")


def extraer_paredes_taxi() -> List[Tuple[int, int]]:
    # Lee las paredes verticales internas directamente desde env.unwrapped.desc de Taxi-v3.
    env_taxi = _obtener_env_taxi_auxiliar()
    desc = getattr(env_taxi.unwrapped, "desc", None)
    paredes: List[Tuple[int, int]] = []
    if desc is None:
        return [(0, 1), (1, 1), (3, 0), (3, 2), (4, 0), (4, 2)]
    for fila in range(5):
        fila_str = "".join(
            ch.decode("utf-8") if isinstance(ch, bytes) else str(ch)
            for ch in desc[fila + 1]
        )
        for col in range(4):
            sep_idx = 2 * (col + 1)
            if sep_idx < len(fila_str) and fila_str[sep_idx] == "|":
                paredes.append((fila, col))
    return paredes


def decodificar_estado_taxi(estado: int) -> Tuple[int, int, int, int]:
    env_taxi = _obtener_env_taxi_auxiliar()
    f, c, pas, dest = env_taxi.unwrapped.decode(int(estado))
    return int(f), int(c), int(pas), int(dest)


def codificar_estado_taxi(fila: int, col: int, pasajero: int, destino: int) -> int:
    env_taxi = _obtener_env_taxi_auxiliar()
    return int(env_taxi.unwrapped.encode(int(fila), int(col), int(pasajero), int(destino)))


def ejecutar_simulacion_completa(cfg: Dict[str, Any]) -> Dict[str, Any]:
    # Entrena AgenteQLearning en un solo lote, evalúa vorazmente y calcula VI opcional.
    clave_env, kwargs_env = construir_kwargs_entorno(cfg)
    env = crear_entorno(clave_env, **kwargs_env)
    try:
        meta = obtener_metadatos_entorno(env, **kwargs_env)

        agente = AgenteQLearning(
            alpha=float(cfg["alpha"]),
            gamma=float(cfg["gamma"]),
            epsilon=float(cfg["epsilon"]),
            epsilon_min=float(cfg["epsilon_min"]),
            epsilon_decay=float(cfg["epsilon_decay"]),
            tipo_decaimiento=str(cfg["tipo_decaimiento"]),
            desempate=str(cfg["desempate"]),
            max_pasos_episodio=int(cfg["max_pasos_episodio"]),
            guardar_historial_cada=int(cfg["guardar_historial_cada"]),
            guardar_trayectoria=True,
            random_state=int(cfg["random_state"]),
        )

        t0 = time.perf_counter()
        agente.entrenar(
            env,
            episodios=int(cfg["episodios"]),
            reiniciar=True,
            valor_inicial_q=float(cfg.get("valor_inicial_q", 0.0)),
        )
        tiempo_entren = time.perf_counter() - t0

        eval_res = agente.evaluar(
            env,
            episodios=int(cfg["episodios_eval"]),
            max_pasos=int(cfg["max_pasos_episodio"]),
            seed=int(cfg["random_state"]),
        )

        vi_ref: Optional[Dict[str, Any]] = None
        if cfg.get("calcular_vi", True):
            max_it_vi = 2000 if float(cfg["gamma"]) >= 1.0 else 10_000
            vi_ref = iteracion_de_valores(
                env,
                gamma=float(cfg["gamma"]),
                theta=1e-8,
                max_iteraciones=max_it_vi,
            )

        delta_q_serie: List[Tuple[int, float]] = []
        hist = agente.historial_
        for i in range(1, len(hist)):
            diff = float(np.max(np.abs(hist[i]["Q"] - hist[i - 1]["Q"])))
            delta_q_serie.append((int(hist[i]["episodio"]), diff))

        episodios_disp = [int(s["episodio"]) for s in hist]
        return {
            "config": dict(cfg),
            "agente": agente,
            "meta": meta,
            "vi_ref": vi_ref,
            "eval_res": eval_res,
            "tiempo_entrenamiento_s": float(tiempo_entren),
            "episodios_disponibles": episodios_disp,
            "delta_q_serie": delta_q_serie,
        }
    finally:
        if hasattr(env, "close"):
            env.close()


def construir_traza_ejemplo_c2() -> List[Dict[str, Any]]:
    # Reproduce paso a paso los 3 episodios controlados de C2 llamando directamente
    # a Cuadricula3x3 y AgenteQLearning.actualizar_q() sin duplicar fórmulas.
    env = Cuadricula3x3()
    try:
        agente = AgenteQLearning(
            alpha=0.5,
            gamma=0.9,
            epsilon=0.0,
            desempate="primero",
            random_state=0,
        )
        agente.inicializar_tabla_q(
            env.observation_space.n, env.action_space.n, valor_inicial=0.0
        )
        meta = obtener_metadatos_entorno(env)
        secuencias = [
            (1, [1, 1, 2, 2], "Ruta rodeando la trampa hacia la meta (+10)"),
            (2, [1, 1, 2, 2], "Segunda pasada: propagación hacia atrás desde s=5 a s=2"),
            (3, [1, 2], "Caída en la celda trampa P (s=4, recompensa -10)"),
        ]

        pasos_traza: List[Dict[str, Any]] = [
            {
                "indice": 0,
                "episodio": 0,
                "paso_ep": 0,
                "descripcion": "Estado inicial: tabla Q₀ inicializada en ceros (36 parámetros).",
                "estado": 0,
                "accion": None,
                "recompensa": 0.0,
                "siguiente_estado": 0,
                "terminado": False,
                "q_antes": 0.0,
                "max_q_sig": 0.0,
                "error_td": 0.0,
                "q_despues": 0.0,
                "Q": agente.Q_.copy(),
                "V": agente.valores_estado().copy(),
                "politica": agente.politica(desempate="primero").copy(),
                "meta": meta,
            }
        ]

        idx_global = 0
        for num_ep, acciones, desc_ep in secuencias:
            estado, _ = env.reset()
            for num_paso, accion in enumerate(acciones, start=1):
                idx_global += 1
                q_antes = float(agente.Q_[estado, accion])
                s_sig, recompensa, terminado, _, _ = env.step(accion)
                max_q_sig = 0.0 if terminado else float(agente.Q_[s_sig].max())
                error_td = agente.actualizar_q(
                    estado=estado,
                    accion=accion,
                    recompensa=recompensa,
                    siguiente_estado=s_sig,
                    terminado=terminado,
                )
                q_despues = float(agente.Q_[estado, accion])
                pasos_traza.append(
                    {
                        "indice": idx_global,
                        "episodio": num_ep,
                        "paso_ep": num_paso,
                        "descripcion": desc_ep,
                        "estado": int(estado),
                        "accion": int(accion),
                        "recompensa": float(recompensa),
                        "siguiente_estado": int(s_sig),
                        "terminado": bool(terminado),
                        "q_antes": q_antes,
                        "max_q_sig": max_q_sig,
                        "error_td": float(error_td),
                        "q_despues": q_despues,
                        "Q": agente.Q_.copy(),
                        "V": agente.valores_estado().copy(),
                        "politica": agente.politica(desempate="primero").copy(),
                        "meta": meta,
                    }
                )
                estado = int(s_sig)
        return pasos_traza
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Análisis visual sobre snapshots (sin lógica RL)
# ---------------------------------------------------------------------------


def obtener_celdas_especiales_dict(meta: Dict[str, Any]) -> Dict[str, set]:
    esp = meta.get("celdas_especiales", {})
    return {
        "inicio": set(esp.get("inicio", [])),
        "meta": set(esp.get("meta", [])),
        "trampa": set(esp.get("trampa", [])),
        "hoyos": set(esp.get("hoyos", [])),
        "acantilado": set(esp.get("acantilado", [])),
        "obstaculo": set(esp.get("obstaculo", [])),
    }


def estado_es_especial_no_transitable(estado: int, esp: Dict[str, set]) -> bool:
    return (
        estado in esp["meta"]
        or estado in esp["trampa"]
        or estado in esp["hoyos"]
        or estado in esp["acantilado"]
        or estado in esp["obstaculo"]
    )


def estado_tiene_empate_total(fila_q: np.ndarray) -> bool:
    return bool(np.ptp(fila_q) <= 1e-12)


def estado_tiene_empate_maximo(fila_q: np.ndarray) -> bool:
    max_val = float(np.max(fila_q))
    return bool(np.sum(np.abs(fila_q - max_val) <= 1e-12) > 1)


def calcular_metricas_vi(
    Q_snap: np.ndarray,
    V_snap: np.ndarray,
    pol_snap: np.ndarray,
    vi_ref: Dict[str, Any],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    V_opt = vi_ref["V"]
    Q_opt = vi_ref["Q"]
    pol_opt = vi_ref["politica"]
    esp = obtener_celdas_especiales_dict(meta)

    estados_activos = [
        s
        for s in range(meta["n_estados"])
        if not estado_es_especial_no_transitable(s, esp)
    ]
    if not estados_activos:
        estados_activos = list(range(meta["n_estados"]))

    coinciden = 0
    coinciden_optimas = 0
    for s in estados_activos:
        if int(pol_snap[s]) == int(pol_opt[s]):
            coinciden += 1
        if abs(float(Q_opt[s, int(pol_snap[s])]) - float(V_opt[s])) <= 1e-8:
            coinciden_optimas += 1

    inicio_lista = meta.get("celdas_especiales", {}).get("inicio", [])
    brecha_s0 = float(abs(V_snap[int(inicio_lista[0])] - V_opt[int(inicio_lista[0])])) if inicio_lista else None
    err_inf = float(np.max(np.abs(V_snap[estados_activos] - V_opt[estados_activos])))
    err_mae = float(np.mean(np.abs(V_snap[estados_activos] - V_opt[estados_activos])))

    return {
        "n_activos": len(estados_activos),
        "coincidencias_exactas": coinciden,
        "pct_coincidencia_exacta": 100.0 * coinciden / len(estados_activos),
        "coincidencias_valor_optimo": coinciden_optimas,
        "pct_valor_optimo": 100.0 * coinciden_optimas / len(estados_activos),
        "brecha_s0": brecha_s0,
        "error_inf": err_inf,
        "error_mae": err_mae,
        "q_diff_inf": float(np.max(np.abs(Q_snap[estados_activos] - Q_opt[estados_activos]))),
    }


# ---------------------------------------------------------------------------
# Motor de renderizado Matplotlib (Cuadrículas, Triángulos Q, Taxi-v3 y Curvas)
# ---------------------------------------------------------------------------


def _color_texto_contraste(rgba: Tuple[float, float, float, float]) -> str:
    luminancia = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return "#0f172a" if luminancia > 0.52 else "#f8fafc"


def dibujar_cuadricula_estandar(
    Q_matriz: np.ndarray,
    V_vector: np.ndarray,
    politica: np.ndarray,
    meta: Dict[str, Any],
    titulo: str,
    modo_mapa: str = "V",
    mostrar_valores: bool = True,
    mostrar_flechas: bool = True,
    trayectoria: Optional[List[Dict[str, Any]]] = None,
    paso_anim: Optional[int] = None,
    estado_resaltado: Optional[int] = None,
    discrepancias: Optional[set] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    filas, columnas = meta["forma_cuadricula"]
    esp = obtener_celdas_especiales_dict(meta)
    simbolos = meta["simbolos_acciones"]

    if figsize is None:
        if columnas >= 10:
            figsize = (10.2, 3.7)
        elif columnas >= 8:
            figsize = (7.4, 6.2)
        else:
            figsize = (5.8, 4.4)

    fig, ax = plt.subplots(figsize=figsize, dpi=130)

    activos = [
        s for s in range(meta["n_estados"]) if not estado_es_especial_no_transitable(s, esp)
    ]
    if modo_mapa == "Q_triangulos" and meta["n_acciones"] == 4:
        valores_rango = Q_matriz[activos].ravel() if activos else Q_matriz.ravel()
    else:
        valores_rango = V_vector[activos] if activos else V_vector

    vmin = float(np.min(valores_rango)) if len(valores_rango) else 0.0
    vmax = float(np.max(valores_rango)) if len(valores_rango) else 1.0
    if abs(vmax - vmin) < 1e-9:
        vmin -= 0.5
        vmax += 0.5

    cmap = plt.get_cmap("YlGnBu")
    norm = Normalize(vmin=vmin, vmax=vmax)

    mapa_triangulos_dir = {}
    for idx_a, simb in enumerate(simbolos):
        if simb == "↑":
            mapa_triangulos_dir["arriba"] = idx_a
        elif simb == "→":
            mapa_triangulos_dir["derecha"] = idx_a
        elif simb == "↓":
            mapa_triangulos_dir["abajo"] = idx_a
        elif simb == "←":
            mapa_triangulos_dir["izquierda"] = idx_a

    tam_flecha = 13 if columnas <= 4 else (8.5 if columnas == 8 else 10)
    tam_val = 8.4 if columnas <= 4 else (5.8 if columnas == 8 else 6.6)

    for f in range(filas):
        for c in range(columnas):
            s = f * columnas + c
            x0, y0 = c - 0.5, f - 0.5

            if s in esp["meta"]:
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, facecolor="#15803d", edgecolor="white", lw=1.4)
                )
                ax.text(c, f - 0.12, "G", ha="center", va="center", color="white", fontsize=tam_flecha + 1, fontweight="bold")
                ax.text(c, f + 0.24, "Meta", ha="center", va="center", color="#dcfce7", fontsize=max(5.8, tam_val - 0.6))
                continue

            if s in esp["trampa"]:
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, facecolor="#b91c1c", edgecolor="white", lw=1.4)
                )
                ax.text(c, f - 0.12, "P", ha="center", va="center", color="white", fontsize=tam_flecha + 1, fontweight="bold")
                ax.text(c, f + 0.24, "Trampa", ha="center", va="center", color="#fee2e2", fontsize=max(5.8, tam_val - 0.6))
                continue

            if s in esp["hoyos"]:
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, facecolor="#1e293b", edgecolor="white", lw=1.4)
                )
                ax.text(c, f - 0.08, "H", ha="center", va="center", color="white", fontsize=tam_flecha + 0.5, fontweight="bold")
                if columnas <= 4:
                    ax.text(c, f + 0.24, "Hoyo", ha="center", va="center", color="#cbd5e1", fontsize=max(6.0, tam_val - 0.8))
                continue

            if s in esp["acantilado"]:
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, facecolor="#1e293b", edgecolor="white", lw=1.2)
                )
                ax.text(c, f, "C", ha="center", va="center", color="#f87171", fontsize=tam_flecha, fontweight="bold")
                continue

            if s in esp["obstaculo"]:
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, facecolor="#475569", edgecolor="white", lw=1.4, hatch="///")
                )
                ax.text(c, f, "#", ha="center", va="center", color="white", fontsize=tam_flecha, fontweight="bold")
                continue

            # Celda transitable activa
            if modo_mapa == "Q_triangulos" and len(mapa_triangulos_dir) == 4:
                poligonos = {
                    "arriba": ([(x0, y0), (x0 + 1, y0), (c, f)], (c, f - 0.30)),
                    "derecha": ([(x0 + 1, y0), (x0 + 1, y0 + 1), (c, f)], (c + 0.30, f)),
                    "abajo": ([(x0, y0 + 1), (x0 + 1, y0 + 1), (c, f)], (c, f + 0.30)),
                    "izquierda": ([(x0, y0), (x0, y0 + 1), (c, f)], (c - 0.30, f)),
                }
                for direccion, (pts, (tx, ty)) in poligonos.items():
                    idx_a = mapa_triangulos_dir[direccion]
                    q_val = float(Q_matriz[s, idx_a])
                    rgba = cmap(norm(q_val))
                    ax.add_patch(
                        patches.Polygon(pts, closed=True, facecolor=rgba, edgecolor="#e2e8f0", lw=0.6)
                    )
                    if mostrar_valores and columnas <= 12:
                        ax.text(
                            tx,
                            ty,
                            f"{q_val:.1f}" if columnas > 4 else f"{q_val:.2f}",
                            ha="center",
                            va="center",
                            fontsize=max(4.8, tam_val - 1.8),
                            color=_color_texto_contraste(rgba),
                        )
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, fill=False, edgecolor="white", lw=1.2)
                )
                if mostrar_flechas:
                    empate_total = estado_tiene_empate_total(Q_matriz[s])
                    simb = "·" if empate_total else simbolos[int(politica[s])]
                    ax.text(
                        c,
                        f,
                        simb,
                        ha="center",
                        va="center",
                        fontsize=max(7.5, tam_flecha - 2.5),
                        fontweight="bold",
                        color="#0f172a",
                        bbox=dict(boxstyle="circle,pad=0.11", facecolor="white", edgecolor="#94a3b8", alpha=0.88),
                    )
            else:
                v_val = float(V_vector[s])
                rgba = cmap(norm(v_val))
                txt_color = _color_texto_contraste(rgba)
                ax.add_patch(
                    patches.Rectangle((x0, y0), 1, 1, facecolor=rgba, edgecolor="white", lw=1.2)
                )
                empate_total = estado_tiene_empate_total(Q_matriz[s])
                empate_max = estado_tiene_empate_maximo(Q_matriz[s])
                if mostrar_flechas:
                    if empate_total:
                        ax.text(
                            c,
                            f - (0.08 if mostrar_valores else 0.0),
                            "·",
                            ha="center",
                            va="center",
                            fontsize=tam_flecha + 2,
                            fontweight="bold",
                            color=txt_color,
                            alpha=0.72,
                        )
                    else:
                        flecha_txt = simbolos[int(politica[s])] + ("*" if empate_max else "")
                        ax.text(
                            c,
                            f - (0.12 if mostrar_valores else 0.0),
                            flecha_txt,
                            ha="center",
                            va="center",
                            fontsize=tam_flecha,
                            fontweight="bold",
                            color=txt_color,
                        )
                if mostrar_valores:
                    formato = f"{v_val:.2f}" if columnas <= 4 else f"{v_val:.1f}"
                    ax.text(
                        c,
                        f + (0.25 if mostrar_flechas else 0.0),
                        formato,
                        ha="center",
                        va="center",
                        fontsize=tam_val,
                        color=txt_color,
                    )

            if s in esp["inicio"]:
                ax.text(
                    x0 + 0.15,
                    y0 + 0.17,
                    "S",
                    ha="center",
                    va="center",
                    fontsize=max(6.2, tam_val - 0.3),
                    fontweight="bold",
                    color="#1d4ed8",
                    bbox=dict(boxstyle="round,pad=0.11", facecolor="#dbeafe", edgecolor="#1d4ed8", lw=0.8),
                )

            if discrepancias is not None and s in discrepancias:
                ax.add_patch(
                    patches.Rectangle((x0 + 0.03, y0 + 0.03), 0.94, 0.94, fill=False, edgecolor="#dc2626", lw=2.2, ls="--")
                )
            if estado_resaltado is not None and s == estado_resaltado:
                ax.add_patch(
                    patches.Rectangle((x0 + 0.04, y0 + 0.04), 0.92, 0.92, fill=False, edgecolor="#f59e0b", lw=2.5)
                )

    # Superposición de trayectoria y marcador del agente (sin tapar la letra central de la celda)
    if trayectoria is not None and paso_anim is not None:
        inicio_s = list(esp["inicio"])[0] if esp["inicio"] else (
            int(trayectoria[0]["estado"]) if trayectoria else 0
        )
        pasos_visibles = trayectoria[:paso_anim]
        estados_recorridos = [inicio_s] + [int(p["siguiente_estado"]) for p in pasos_visibles]
        coords = [divmod(st_idx, columnas) for st_idx in estados_recorridos]

        if len(coords) >= 2:
            xs = [col_i for _, col_i in coords]
            ys = [fil_i for fil_i, _ in coords]
            ax.plot(xs, ys, color="#f97316", lw=2.2, ls="--", alpha=0.88, zorder=5)
            ax.scatter(xs[:-1], ys[:-1], color="#fb923c", s=22, zorder=6)

        ag_f, ag_c = coords[-1]
        # Resaltar el borde de la celda actual del agente + colocar insignia "A" en esquina superior derecha
        ax.add_patch(
            patches.Rectangle(
                (ag_c - 0.47, ag_f - 0.47),
                0.94,
                0.94,
                fill=False,
                edgecolor="#f97316",
                lw=2.8,
                zorder=7,
            )
        )
        badge_x = ag_c + 0.30
        badge_y = ag_f - 0.30
        ax.scatter(
            [badge_x],
            [badge_y],
            s=145 if columnas <= 4 else 95,
            color="#f97316",
            edgecolor="#ffffff",
            linewidth=1.6,
            zorder=8,
        )
        ax.text(
            badge_x,
            badge_y,
            "A",
            ha="center",
            va="center",
            color="white",
            fontsize=8.0 if columnas <= 4 else 6.8,
            fontweight="bold",
            zorder=9,
        )

    ax.set_xlim(-0.5, columnas - 0.5)
    ax.set_ylim(filas - 0.5, -0.5)
    ax.set_xticks(range(columnas))
    ax.set_yticks(range(filas))
    ax.set_xlabel("Columna", fontsize=8.5)
    ax.set_ylabel("Fila", fontsize=8.5)
    ax.set_title(titulo, fontsize=9.8, fontweight="bold", pad=8)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Q(s, a)" if modo_mapa == "Q_triangulos" else "V(s) = max Q(s, a)", fontsize=8.3)
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    return fig


def dibujar_cuadricula_taxi(
    Q_matriz: np.ndarray,
    V_vector: np.ndarray,
    politica: np.ndarray,
    meta: Dict[str, Any],
    pasajero: int,
    destino: int,
    titulo: str,
    mostrar_valores: bool = True,
    mostrar_flechas: bool = True,
    trayectoria: Optional[List[Dict[str, Any]]] = None,
    paso_anim: Optional[int] = None,
    discrepancias: Optional[set] = None,
    figsize: Tuple[float, float] = (6.0, 5.0),
) -> plt.Figure:
    simbolos = meta["simbolos_acciones"]
    paredes = extraer_paredes_taxi()

    estados_5x5 = np.zeros((5, 5), dtype=np.int64)
    V_5x5 = np.zeros((5, 5), dtype=np.float64)
    for f in range(5):
        for c in range(5):
            s = codificar_estado_taxi(f, c, pasajero, destino)
            estados_5x5[f, c] = s
            V_5x5[f, c] = float(V_vector[s])

    vmin = float(np.min(V_5x5))
    vmax = float(np.max(V_5x5))
    if abs(vmax - vmin) < 1e-9:
        vmin -= 0.5
        vmax += 0.5

    cmap = plt.get_cmap("YlGnBu")
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=figsize, dpi=130)

    for f in range(5):
        for c in range(5):
            s = int(estados_5x5[f, c])
            v_val = float(V_5x5[f, c])
            rgba = cmap(norm(v_val))
            txt_color = _color_texto_contraste(rgba)
            x0, y0 = c - 0.5, f - 0.5

            ax.add_patch(
                patches.Rectangle((x0, y0), 1, 1, facecolor=rgba, edgecolor="#e2e8f0", lw=1.0)
            )

            empate_total = estado_tiene_empate_total(Q_matriz[s])
            if mostrar_flechas:
                simb = "·" if empate_total else simbolos[int(politica[s])]
                ax.text(
                    c,
                    f - (0.08 if mostrar_valores else 0.0),
                    simb,
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=txt_color,
                )
            if mostrar_valores:
                ax.text(
                    c,
                    f + (0.27 if mostrar_flechas else 0.0),
                    f"{v_val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color=txt_color,
                )

            if discrepancias is not None and s in discrepancias:
                ax.add_patch(
                    patches.Rectangle((x0 + 0.04, y0 + 0.04), 0.92, 0.92, fill=False, edgecolor="#dc2626", lw=2.0, ls="--")
                )

    for pf, pc in paredes:
        ax.plot([pc + 0.5, pc + 0.5], [pf - 0.5, pf + 0.5], color="#0f172a", lw=4.0, zorder=6)

    letras = ["R", "G", "Y", "B"]
    for idx_p, (_, (pf, pc), color_p) in enumerate(PARADAS_TAXI):
        etiqueta = letras[idx_p] + ("★" if idx_p == destino else "")
        ax.text(
            pc - 0.34,
            pf - 0.34,
            etiqueta,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=color_p, edgecolor="white", lw=0.8),
            zorder=7,
        )

    if pasajero in (0, 1, 2, 3):
        _, (pf_p, pc_p), _ = PARADAS_TAXI[pasajero]
        ax.text(
            pc_p + 0.30,
            pf_p - 0.32,
            "Pas",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#fde047", edgecolor="#854d0e", lw=0.8),
            zorder=7,
        )

    if trayectoria is not None and paso_anim is not None and len(trayectoria) > 0:
        pasos_vis = trayectoria[:paso_anim]
        estados_rec = [int(trayectoria[0]["estado"])] + [int(p["siguiente_estado"]) for p in pasos_vis]
        coords_taxi = [decodificar_estado_taxi(s_i) for s_i in estados_rec]
        if len(coords_taxi) >= 2:
            xs = [c_i for _, c_i, _, _ in coords_taxi]
            ys = [f_i for f_i, _, _, _ in coords_taxi]
            ax.plot(xs, ys, color="#f97316", lw=2.1, ls="--", alpha=0.88, zorder=8)
        tf, tc, tpas, _ = coords_taxi[-1]
        color_taxi = "#16a34a" if tpas == 4 else "#f97316"
        ax.add_patch(
            patches.Rectangle((tc - 0.47, tf - 0.47), 0.94, 0.94, fill=False, edgecolor=color_taxi, lw=2.8, zorder=8)
        )
        # Insignia T / T+ en esquina superior derecha para no cubrir el símbolo central (P/D/flecha)
        bx, by = tc + 0.30, tf - 0.30
        ax.scatter([bx], [by], s=175, color=color_taxi, edgecolor="white", lw=1.6, zorder=9)
        ax.text(bx, by, "T+" if tpas == 4 else "T", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=10)

    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(4.5, -0.5)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel("Columna", fontsize=8.5)
    ax.set_ylabel("Fila", fontsize=8.5)
    ax.set_title(titulo, fontsize=9.6, fontweight="bold", pad=8)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("V(s) en proyección 5×5", fontsize=8.3)
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    return fig


def dibujar_curvas_aprendizaje(
    agente: AgenteQLearning,
    delta_q_serie: List[Tuple[int, float]],
    episodio_actual: int,
    ventana: int,
    meta: Dict[str, Any],
) -> plt.Figure:
    recompensas = np.asarray(agente.recompensas_por_episodio_, dtype=np.float64)
    pasos = np.asarray(agente.pasos_por_episodio_, dtype=np.float64)
    epsilons = np.asarray(agente.epsilons_por_episodio_, dtype=np.float64)
    n_ep = len(recompensas)
    x_ep = np.arange(1, n_ep + 1)

    w = max(1, min(int(ventana), n_ep))
    filtro = np.ones(w, dtype=np.float64) / float(w)
    rec_mm = np.convolve(recompensas, filtro, mode="valid")
    pasos_mm = np.convolve(pasos, filtro, mode="valid")
    x_mm = np.arange(w, n_ep + 1)

    fig, ejes = plt.subplots(2, 2, figsize=(10.8, 5.8), dpi=130)

    ax = ejes[0, 0]
    ax.plot(x_ep, recompensas, color="#93c5fd", lw=0.7, alpha=0.55, label="Episodio")
    ax.plot(x_mm, rec_mm, color="#1d4ed8", lw=1.8, label=f"Media móvil ({w})")
    if meta["nombre"] == "cliff_walking":
        ax.axhline(-13.0, color="#16a34a", ls="--", lw=1.0, label="Óptimo (-13)")
    elif meta["nombre"] == "cuadricula_3x3":
        ax.axhline(7.0, color="#16a34a", ls="--", lw=1.0, label="Ref. 3×3 (+7)")
    ax.axvline(episodio_actual, color="#dc2626", ls=":", lw=1.5, label=f"Ep. {episodio_actual}")
    ax.set_title("(a) Recompensa acumulada por episodio", fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5)

    ax = ejes[0, 1]
    ax.plot(x_ep, pasos, color="#c4b5fd", lw=0.7, alpha=0.55, label="Episodio")
    ax.plot(x_mm, pasos_mm, color="#6d28d9", lw=1.8, label=f"Media móvil ({w})")
    ax.axvline(episodio_actual, color="#dc2626", ls=":", lw=1.5)
    ax.set_title("(b) Longitud del episodio (pasos)", fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Pasos")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5)

    ax = ejes[1, 0]
    ax.plot(x_ep, epsilons, color="#0f766e", lw=2.0, label="ε por episodio")
    ax.axvline(episodio_actual, color="#dc2626", ls=":", lw=1.5)
    ax.set_title("(c) Evolución de la tasa de exploración (ε)", fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("ε")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5)

    ax = ejes[1, 1]
    if delta_q_serie:
        x_dq = [ep for ep, _ in delta_q_serie]
        y_dq = [val for _, val in delta_q_serie]
        ax.plot(x_dq, y_dq, color="#d97706", lw=1.8, label="max |Qₜ − Qₜ₋₁|")
        ax.axvline(episodio_actual, color="#dc2626", ls=":", lw=1.5)
        ax.legend(fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "Se requieren ≥ 2 capturas\nen historial_.", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("(d) Cambio máximo de tabla Q entre capturas", fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("‖ΔQ‖∞")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


def dibujar_barras_q_estado(
    fila_q: np.ndarray,
    nombres_acciones: Tuple[str, ...],
    simbolos_acciones: Tuple[str, ...],
    estado: int,
    subtitulo: str = "",
) -> plt.Figure:
    etiquetas = [f"{i}: {nom} ({simb})" for i, (nom, simb) in enumerate(zip(nombres_acciones, simbolos_acciones))]
    max_val = float(np.max(fila_q))
    colores = [
        "#16a34a" if abs(float(v) - max_val) <= 1e-12 else "#3b82f6"
        for v in fila_q
    ]

    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=130)
    barras = ax.barh(etiquetas, fila_q, color=colores, edgecolor="#1e293b", lw=0.6)
    ax.axvline(0.0, color="#64748b", lw=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Valor estimado Q(s, a)")
    titulo = f"Valores Q para estado s = {estado}"
    if subtitulo:
        titulo += f" · {subtitulo}"
    ax.set_title(titulo, fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)

    rango = float(np.ptp(fila_q)) if np.ptp(fila_q) > 0 else 1.0
    margen = max(0.05, 0.04 * rango)
    xmin_bar = min(0.0, float(np.min(fila_q))) - 0.25 * rango - margen
    xmax_bar = max(0.0, float(np.max(fila_q))) + 0.25 * rango + margen
    ax.set_xlim(xmin_bar, xmax_bar)
    for barra, val in zip(barras, fila_q):
        pos_x = float(val) + margen if val >= 0 else float(val) - margen
        ha = "left" if val >= 0 else "right"
        ax.text(pos_x, barra.get_y() + barra.get_height() / 2, f"{val:.4f}", va="center", ha=ha, fontsize=8.5)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Gestión de estado inicial, callbacks reactivos y configuración
# ---------------------------------------------------------------------------


def _inicializar_widget_defaults() -> None:
    if "ui_inicializado" not in st.session_state:
        base = DEFAULTS_POR_ENTORNO["cuadricula_3x3"]
        st.session_state["ui_preset"] = "C2 · Cuadrícula 3×3 (convergencia base)"
        st.session_state["ui_entorno"] = "cuadricula_3x3"
        st.session_state["ui_entorno_prev"] = "cuadricula_3x3"
        st.session_state["ui_is_slippery"] = base["is_slippery"]
        st.session_state["ui_map_name"] = base["map_name"]
        st.session_state["ui_alpha"] = base["alpha"]
        st.session_state["ui_gamma"] = base["gamma"]
        st.session_state["ui_epsilon"] = base["epsilon"]
        st.session_state["ui_epsilon_min"] = base["epsilon_min"]
        st.session_state["ui_epsilon_decay"] = base["epsilon_decay"]
        st.session_state["ui_tipo_decaimiento"] = base["tipo_decaimiento"]
        st.session_state["ui_desempate"] = base["desempate"]
        st.session_state["ui_episodios"] = base["episodios"]
        st.session_state["ui_max_pasos"] = base["max_pasos_episodio"]
        st.session_state["ui_episodios_eval"] = base["episodios_eval"]
        st.session_state["ui_seed"] = base["random_state"]
        st.session_state["ui_valor_q0"] = base["valor_inicial_q"]
        st.session_state["ui_hist_cada_auto"] = True
        st.session_state["ui_hist_cada_manual"] = 1
        st.session_state["ui_calcular_vi"] = True
        st.session_state["ui_es_estoc_3x3"] = False
        st.session_state["ui_prob_exito_3x3"] = 0.80
        st.session_state["ui_r_paso_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_paso"])
        st.session_state["ui_r_meta_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_meta"])
        st.session_state["ui_r_trampa_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_trampa"])
        st.session_state["ui_obs_3x3"] = []
        st.session_state["ui_inicializado"] = True


def _asegurar_claves_condicionales() -> None:
    ent = st.session_state.get("ui_entorno", "cuadricula_3x3")
    base = DEFAULTS_POR_ENTORNO.get(ent, DEFAULTS_POR_ENTORNO["cuadricula_3x3"])
    st.session_state.setdefault("ui_is_slippery", base["is_slippery"])
    st.session_state.setdefault("ui_map_name", base["map_name"])
    st.session_state.setdefault("ui_epsilon_min", base["epsilon_min"])
    st.session_state.setdefault("ui_epsilon_decay", base["epsilon_decay"])
    st.session_state.setdefault("ui_hist_cada_manual", 1)
    st.session_state.setdefault("ui_es_estoc_3x3", False)
    st.session_state.setdefault("ui_prob_exito_3x3", 0.80)
    st.session_state.setdefault("ui_r_paso_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_paso"]))
    st.session_state.setdefault("ui_r_meta_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_meta"]))
    st.session_state.setdefault("ui_r_trampa_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_trampa"]))
    st.session_state.setdefault("ui_obs_3x3", [])


def _aplicar_valores_ui(valores: Dict[str, Any]) -> None:
    mapa = {
        "entorno": "ui_entorno",
        "is_slippery": "ui_is_slippery",
        "map_name": "ui_map_name",
        "alpha": "ui_alpha",
        "gamma": "ui_gamma",
        "epsilon": "ui_epsilon",
        "epsilon_min": "ui_epsilon_min",
        "epsilon_decay": "ui_epsilon_decay",
        "tipo_decaimiento": "ui_tipo_decaimiento",
        "desempate": "ui_desempate",
        "episodios": "ui_episodios",
        "max_pasos_episodio": "ui_max_pasos",
        "episodios_eval": "ui_episodios_eval",
        "random_state": "ui_seed",
        "valor_inicial_q": "ui_valor_q0",
    }
    for k_src, k_dst in mapa.items():
        if k_src in valores:
            st.session_state[k_dst] = valores[k_src]


def _on_preset_change() -> None:
    preset_nombre = st.session_state["ui_preset"]
    datos = PRESETS_ESCENARIOS.get(preset_nombre)
    if datos is not None:
        _aplicar_valores_ui(datos)
        st.session_state["ui_entorno_prev"] = st.session_state["ui_entorno"]


def _on_entorno_change() -> None:
    nuevo_env = st.session_state["ui_entorno"]
    if nuevo_env != st.session_state.get("ui_entorno_prev"):
        _aplicar_valores_ui(DEFAULTS_POR_ENTORNO[nuevo_env])
        st.session_state["ui_preset"] = "Personalizado"
        st.session_state["ui_entorno_prev"] = nuevo_env


def _restablecer_defaults_entorno() -> None:
    ent = st.session_state.get("ui_entorno", "cuadricula_3x3")
    _aplicar_valores_ui(DEFAULTS_POR_ENTORNO[ent])
    st.session_state["ui_es_estoc_3x3"] = False
    st.session_state["ui_prob_exito_3x3"] = 0.80
    st.session_state["ui_r_paso_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_paso"])
    st.session_state["ui_r_meta_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_meta"])
    st.session_state["ui_r_trampa_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_trampa"])
    st.session_state["ui_obs_3x3"] = []
    st.session_state["ui_preset"] = "Personalizado"


# Callbacks de navegación instantánea (sin desfase de 1 clic en Streamlit)
def _cb_cambiar_ep(episodios_disp: List[int], delta: int) -> None:
    actual = st.session_state.get("ep_sel", episodios_disp[-1])
    if actual not in episodios_disp:
        st.session_state["ep_sel"] = episodios_disp[-1]
        st.session_state["paso_anim"] = 0
        return
    pos = episodios_disp.index(actual)
    nueva_pos = max(0, min(len(episodios_disp) - 1, pos + delta))
    st.session_state["ep_sel"] = episodios_disp[nueva_pos]
    st.session_state["paso_anim"] = 0


def _cb_ir_paso(nuevo_paso: int, max_paso: int) -> None:
    st.session_state["paso_anim"] = max(0, min(max_paso, int(nuevo_paso)))


def _cb_mover_paso(delta: int, max_paso: int) -> None:
    actual = int(st.session_state.get("paso_anim", 0))
    st.session_state["paso_anim"] = max(0, min(max_paso, actual + delta))


def _cb_cambio_modo_tray() -> None:
    st.session_state["paso_anim"] = 0


def _recolectar_config_actual() -> Dict[str, Any]:
    episodios = int(st.session_state.get("ui_episodios", 200))
    hist_cada = (
        recomendar_frecuencia_historial(episodios)
        if st.session_state.get("ui_hist_cada_auto", True)
        else int(st.session_state.get("ui_hist_cada_manual", 1))
    )
    return {
        "entorno": st.session_state.get("ui_entorno", "cuadricula_3x3"),
        "is_slippery": bool(st.session_state.get("ui_is_slippery", False)),
        "map_name": str(st.session_state.get("ui_map_name", "4x4")),
        "alpha": float(st.session_state.get("ui_alpha", 0.50)),
        "gamma": float(st.session_state.get("ui_gamma", 0.90)),
        "epsilon": float(st.session_state.get("ui_epsilon", 0.20)),
        "epsilon_min": float(st.session_state.get("ui_epsilon_min", 0.01)),
        "epsilon_decay": float(st.session_state.get("ui_epsilon_decay", 0.9800)),
        "tipo_decaimiento": str(st.session_state.get("ui_tipo_decaimiento", "exponencial")),
        "desempate": str(st.session_state.get("ui_desempate", "primero")),
        "episodios": episodios,
        "max_pasos_episodio": int(st.session_state.get("ui_max_pasos", 50)),
        "episodios_eval": int(st.session_state.get("ui_episodios_eval", 5)),
        "random_state": int(st.session_state.get("ui_seed", 42)),
        "valor_inicial_q": float(st.session_state.get("ui_valor_q0", 0.0)),
        "guardar_historial_cada": max(1, hist_cada),
        "calcular_vi": bool(st.session_state.get("ui_calcular_vi", True)),
        "es_estocastico_3x3": bool(st.session_state.get("ui_es_estoc_3x3", False)),
        "prob_exito_3x3": float(st.session_state.get("ui_prob_exito_3x3", 0.80)),
        "recompensa_paso": float(st.session_state.get("ui_r_paso_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_paso"]))),
        "recompensa_meta": float(st.session_state.get("ui_r_meta_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_meta"]))),
        "recompensa_trampa": float(st.session_state.get("ui_r_trampa_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_trampa"]))),
        "obstaculos_3x3": tuple(sorted(st.session_state.get("ui_obs_3x3", []))),
    }


def _render_kpis_responsivos(
    agente: AgenteQLearning,
    eval_res: Dict[str, Any],
    sim: Dict[str, Any],
) -> None:
    # Tarjetas KPI con CSS Grid auto-fit (se adaptan automáticamente a cualquier ancho de pantalla).
    ult_n = min(100, len(agente.recompensas_por_episodio_))
    rec_entren_ult = float(np.mean(agente.recompensas_por_episodio_[-ult_n:]))
    n_params = f"{agente.contar_parametros():,}".replace(",", " ")
    n_caps = len(sim["episodios_disponibles"])

    html = f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Parámetros |S| × |A|</div>
            <div class="kpi-value">{n_params}</div>
            <div class="kpi-sub">{agente.n_estados_} estados × {agente.n_acciones_} acciones</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Entren. (últ. {ult_n} ep.)</div>
            <div class="kpi-value">{rec_entren_ult:.2f}</div>
            <div class="kpi-sub">Política ε-voraz</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Evaluación voraz (ε=0)</div>
            <div class="kpi-value">{eval_res['recompensa_media']:.2f}</div>
            <div class="kpi-sub">DE: {eval_res['recompensa_std']:.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Éxito eval. / Pasos</div>
            <div class="kpi-value">{100.0 * eval_res['tasa_exito']:.1f} %</div>
            <div class="kpi-sub">{eval_res['pasos_medios']:.1f} pasos medios</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Tiempo ejecución</div>
            <div class="kpi-value">{sim['tiempo_entrenamiento_s']:.2f} s</div>
            <div class="kpi-sub">{n_caps} capturas en historial_</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Interfaz principal Streamlit
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Simulador Interactivo · Q-Learning (Grupo 3)",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="auto",
        menu_items={},
    )
    st.markdown(CSS_RESPONSIVO_OFFLINE, unsafe_allow_html=True)

    _inicializar_widget_defaults()
    _asegurar_claves_condicionales()

    # ---------------------- BARRA LATERAL (CONTROLES) ----------------------
    with st.sidebar:
        st.header("Configuración", anchor=False)
        st.caption("Grupo 3 · Q-Learning desde cero (100 % offline)")

        # Botón principal visible arriba también para acceso rápido sin scroll
        btn_entrenar_top = st.button(
            "▶ Entrenar / Ejecutar simulación",
            type="primary",
            use_container_width=True,
            key="btn_entrenar_top",
        )

        st.selectbox(
            "Escenario preconfigurado (C2 / C5 / Defensa)",
            options=list(PRESETS_ESCENARIOS.keys()),
            key="ui_preset",
            on_change=_on_preset_change,
        )
        preset_info = PRESETS_ESCENARIOS.get(st.session_state["ui_preset"])
        if preset_info and "nota" in preset_info:
            st.info(preset_info["nota"])

        st.subheader("1. Entorno MDP", anchor=False)
        st.selectbox(
            "Entorno offline",
            options=list(OPCIONES_ENTORNO.keys()),
            format_func=lambda k: OPCIONES_ENTORNO[k],
            key="ui_entorno",
            on_change=_on_entorno_change,
        )

        if st.session_state["ui_entorno"] == "frozen_lake":
            st.checkbox(
                "Hielo resbaladizo (is_slippery · estocástico)",
                key="ui_is_slippery",
            )
            st.selectbox(
                "Tamaño del mapa FrozenLake",
                options=["4x4", "8x8"],
                key="ui_map_name",
            )
        elif st.session_state["ui_entorno"] == "cuadricula_3x3":
            with st.expander("Opciones de Cuadrícula 3×3"):
                st.checkbox("Dinámica estocástica", key="ui_es_estoc_3x3")
                if st.session_state.get("ui_es_estoc_3x3", False):
                    st.slider(
                        "Probabilidad de éxito",
                        min_value=0.40,
                        max_value=1.00,
                        step=0.05,
                        key="ui_prob_exito_3x3",
                    )
                st.number_input("Recompensa por paso", step=0.5, key="ui_r_paso_3x3")
                st.number_input("Recompensa en meta (G)", step=1.0, key="ui_r_meta_3x3")
                st.number_input("Recompensa en trampa (P)", step=1.0, key="ui_r_trampa_3x3")
                st.multiselect(
                    "Estados obstáculo (#)",
                    options=[1, 2, 3, 5, 6, 7],
                    key="ui_obs_3x3",
                )

        st.subheader("2. Hiperparámetros", anchor=False)
        st.slider("Tasa de aprendizaje (α)", 0.01, 1.00, step=0.01, key="ui_alpha")
        st.slider("Factor de descuento (γ)", 0.00, 1.00, step=0.01, key="ui_gamma")
        st.slider("Exploración inicial (ε₀)", 0.00, 1.00, step=0.01, key="ui_epsilon")

        st.selectbox(
            "Decaimiento de ε",
            options=["ninguno", "exponencial", "lineal"],
            key="ui_tipo_decaimiento",
        )
        if st.session_state["ui_tipo_decaimiento"] != "ninguno":
            st.slider("Piso mínimo (ε_min)", 0.00, 1.00, step=0.01, key="ui_epsilon_min")
        if st.session_state["ui_tipo_decaimiento"] == "exponencial":
            st.number_input(
                "Factor de decaimiento (d)",
                min_value=0.5000,
                max_value=1.0000,
                step=0.0010,
                format="%.4f",
                key="ui_epsilon_decay",
            )

        st.radio(
            "Desempate en argmax",
            options=["primero", "aleatorio"],
            horizontal=True,
            key="ui_desempate",
            help="En FrozenLake con recompensas dispersas (0), 'aleatorio' evita estancarse contra el borde izquierdo.",
        )

        st.subheader("3. Entrenamiento y Semilla", anchor=False)
        st.slider("Episodios", 10, 3000, step=10, key="ui_episodios")
        st.number_input(
            "Semilla (random_state)",
            min_value=0,
            max_value=99999,
            step=1,
            key="ui_seed",
        )

        with st.expander("Opciones avanzadas (pasos, Q₀, historial, VI)"):
            st.number_input("Límite de pasos/episodio", 10, 500, step=10, key="ui_max_pasos")
            st.number_input(
                "Valor inicial Q₀",
                min_value=-10.0,
                max_value=20.0,
                step=0.5,
                key="ui_valor_q0",
                help="Valores positivos (ej. +5.0) activan inicialización optimista.",
            )
            st.number_input("Episodios evaluación voraz (ε=0)", 1, 200, step=1, key="ui_episodios_eval")
            st.checkbox(
                "Frecuencia automática de historial_",
                key="ui_hist_cada_auto",
                help="Ajusta guardar_historial_cada según los episodios para mantener fluidez.",
            )
            if not st.session_state["ui_hist_cada_auto"]:
                st.number_input("Guardar snapshot cada N ep.", 1, 200, step=1, key="ui_hist_cada_manual")
            st.checkbox("Calcular Iteración de Valores (VI)", key="ui_calcular_vi")

        col_sb1, col_sb2 = st.columns([1.4, 1.0])
        btn_entrenar_bot = col_sb1.button(
            "▶ Entrenar",
            type="primary",
            use_container_width=True,
            key="btn_entrenar_bot",
        )
        col_sb2.button(
            "↺ Reset",
            use_container_width=True,
            on_click=_restablecer_defaults_entorno,
            help="Restablece los valores base del entorno actual.",
        )

    cfg_actual = _recolectar_config_actual()
    btn_reentrenar_inline = False

    # Detectar si hay cambios pendientes antes de renderizar la vista principal
    hay_cambios_pendientes = (
        "simulacion" in st.session_state and st.session_state["simulacion"]["config"] != cfg_actual
    )

    if "simulacion" not in st.session_state or btn_entrenar_top or btn_entrenar_bot:
        with st.spinner("Entrenando AgenteQLearning (modelo propio) y generando historial_..."):
            sim = ejecutar_simulacion_completa(cfg_actual)
            st.session_state["simulacion"] = sim
            st.session_state["ep_sel"] = sim["episodios_disponibles"][-1]
            st.session_state["paso_anim"] = 0
            hay_cambios_pendientes = False

    sim = st.session_state["simulacion"]
    agente: AgenteQLearning = sim["agente"]
    meta: Dict[str, Any] = sim["meta"]
    vi_ref: Optional[Dict[str, Any]] = sim["vi_ref"]
    eval_res: Dict[str, Any] = sim["eval_res"]
    episodios_disp: List[int] = sim["episodios_disponibles"]
    cfg_run: Dict[str, Any] = sim["config"]

    # ---------------------- BARRA SUPERIOR MÍNIMA (RERUN + CLEAR CACHE) ----------------------
    util_esp, util_rerun, util_cache = st.columns([5.6, 1.15, 1.35])
    with util_esp:
        st.empty()
    if util_rerun.button("🔄 Rerun", use_container_width=True, key="btn_util_rerun"):
        st.rerun()
    if util_cache.button("🧹 Clear cache", use_container_width=True, key="btn_util_clear_cache"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state.pop("simulacion", None)
        st.session_state["paso_anim"] = 0
        st.rerun()

    # ---------------------- ENCABEZADO RESPONSIVO Y KPIs ----------------------
    dinamica_lbl = "Estocástica" if meta["es_estocastico"] else "Determinista"
    dinamica_cls = "sim-badge-warn" if meta["es_estocastico"] else "sim-badge-ok"
    st.markdown(
        f"""
        <div class="sim-header">
            <div style="font-size:clamp(1.18rem, 2.1vw, 1.75rem);font-weight:700;line-height:1.2;">🧭 Simulador Interactivo de Q-Learning Tabular</div>
            <div class="sim-badges">
                <span class="sim-badge sim-badge-info">{meta['id_entorno']}</span>
                <span class="sim-badge {dinamica_cls}">{dinamica_lbl}</span>
                <span class="sim-badge">α={cfg_run['alpha']:.2f} · γ={cfg_run['gamma']:.2f} · ε₀={cfg_run['epsilon']:.2f}</span>
                <span class="sim-badge">Semilla {cfg_run['random_state']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hay_cambios_pendientes:
        wcol1, wcol2 = st.columns([4.2, 1.3])
        wcol1.warning(
            "Hay cambios pendientes en la configuración de la barra lateral. "
            "Ejecuta el entrenamiento para actualizar las gráficas."
        )
        btn_reentrenar_inline = wcol2.button(
            "▶ Aplicar y entrenar",
            type="primary",
            use_container_width=True,
        )
        if btn_reentrenar_inline:
            with st.spinner("Entrenando AgenteQLearning con la nueva configuración..."):
                sim = ejecutar_simulacion_completa(cfg_actual)
                st.session_state["simulacion"] = sim
                st.session_state["ep_sel"] = sim["episodios_disponibles"][-1]
                st.session_state["paso_anim"] = 0
                st.rerun()

    _render_kpis_responsivos(agente, eval_res, sim)

    # ---------------------- PESTAÑAS PRINCIPALES ----------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🗺️ Cuadrícula y Animación",
            "📈 Curvas de Aprendizaje",
            "🎯 Comparación con Óptimo (VI)",
            "🔍 Inspector de Tabla Q",
            "📝 Ejemplo a Mano (C2 · 3×3)",
        ]
    )

    # ==================== TAB 1: CUADRÍCULA Y ANIMACIÓN ====================
    with tab1:
        if st.session_state.get("ep_sel") not in episodios_disp:
            st.session_state["ep_sel"] = episodios_disp[-1]

        # Contenedor superior de navegación de episodios y opciones de mapa
        with st.container(border=True):
            n1, n2, n3, n4 = st.columns([3.8, 1.0, 1.0, 1.5])
            with n1:
                ep_seleccionado = st.select_slider(
                    "Episodio capturado en historial_",
                    options=episodios_disp,
                    key="ep_sel",
                )
            with n2:
                st.markdown("<div class='ep-btn-spacer'></div>", unsafe_allow_html=True)
                st.button(
                    "◀ Ep. ant.",
                    use_container_width=True,
                    on_click=_cb_cambiar_ep,
                    args=(episodios_disp, -1),
                )
            with n3:
                st.markdown("<div class='ep-btn-spacer'></div>", unsafe_allow_html=True)
                st.button(
                    "Ep. sig. ▶",
                    use_container_width=True,
                    on_click=_cb_cambiar_ep,
                    args=(episodios_disp, 1),
                )
            with n4:
                st.markdown("<div class='ep-btn-spacer'></div>", unsafe_allow_html=True)
                animar_episodios = st.button("▶ Evolución ep.", use_container_width=True)

            opt1, opt2, opt3 = st.columns([2.1, 2.3, 1.6])
            with opt1:
                if meta["nombre"] == "taxi":
                    modo_mapa = "V"
                    st.caption("Vista activa: Proyección 5×5 de V(s) para Taxi-v3.")
                else:
                    modo_mapa_lbl = st.radio(
                        "Mapa de calor",
                        options=["V(s) = max Q", "Q(s, a) (4 triángulos)"],
                        horizontal=True,
                    )
                    modo_mapa = "Q_triangulos" if "triángulos" in modo_mapa_lbl else "V"
            with opt2:
                modo_tray = st.radio(
                    "Trayectoria animada",
                    options=[
                        "Entrenamiento (ε-voraz)",
                        "Evaluación voraz (ε=0)",
                    ],
                    horizontal=True,
                    on_change=_cb_cambio_modo_tray,
                )
            with opt3:
                c_vis1, c_vis2 = st.columns(2)
                mostrar_valores = c_vis1.checkbox("Valores", value=True)
                mostrar_flechas = c_vis2.checkbox("Flechas", value=True)

        idx_snap = episodios_disp.index(ep_seleccionado)
        snap = agente.historial_[idx_snap]
        es_modo_eval = "Evaluación" in modo_tray

        trayectoria_activa = (
            eval_res["trayectoria_ejemplo"] if es_modo_eval else snap["trayectoria"]
        )
        max_paso_tray = len(trayectoria_activa)
        if st.session_state.get("paso_anim", 0) > max_paso_tray:
            st.session_state["paso_anim"] = max_paso_tray

        # Contenedor de animación paso a paso del agente (callbacks instantáneos sin lag)
        with st.container(border=True):
            p_top1, p_top2 = st.columns([3.4, 1.6])
            with p_top1:
                if max_paso_tray > 0:
                    paso_actual = st.slider(
                        f"Paso del agente en la trayectoria (0 a {max_paso_tray})",
                        min_value=0,
                        max_value=max_paso_tray,
                        key="paso_anim",
                    )
                else:
                    paso_actual = 0
                    st.caption("Sin pasos registrados en esta trayectoria.")
            with p_top2:
                velocidad_ms = st.slider("Velocidad (ms/paso)", 40, 800, 160, step=20)

            b1, b2, b3, b4, b5 = st.columns([1.0, 1.0, 1.0, 1.4, 1.0])
            b1.button(
                "⏮ Inicio",
                use_container_width=True,
                on_click=_cb_ir_paso,
                args=(0, max_paso_tray),
            )
            b2.button(
                "◀ Paso",
                use_container_width=True,
                on_click=_cb_mover_paso,
                args=(-1, max_paso_tray),
            )
            b3.button(
                "Paso ▶",
                use_container_width=True,
                on_click=_cb_mover_paso,
                args=(1, max_paso_tray),
            )
            reproducir_tray = b4.button("▶ Animar agente", use_container_width=True)
            b5.button(
                "Final ⏭",
                use_container_width=True,
                on_click=_cb_ir_paso,
                args=(max_paso_tray, max_paso_tray),
            )

        # Para Taxi-v3: controles de proyección 5×5 siempre sincronizados con paso_actual
        taxi_pasajero, taxi_destino = 0, 1
        sincronizar_taxi = True
        if meta["nombre"] == "taxi":
            with st.container(border=True):
                tcol1, tcol2, tcol3 = st.columns([2.0, 2.0, 1.8])
                sincronizar_taxi = tcol3.checkbox(
                    "Seguir pasajero/destino del paso",
                    value=True,
                    help="Actualiza la rebanada 5×5 según el estado real del agente en cada paso.",
                )
                if not sincronizar_taxi or not trayectoria_activa:
                    taxi_pasajero = tcol1.selectbox(
                        "Ubicación del pasajero",
                        options=list(range(5)),
                        format_func=lambda i: UBICACIONES_PASAJERO_TAXI[i],
                    )
                    taxi_destino = tcol2.selectbox(
                        "Destino del viaje",
                        options=list(range(4)),
                        format_func=lambda i: DESTINOS_TAXI[i],
                        index=1,
                    )
                else:
                    st_actual_taxi = (
                        int(trayectoria_activa[0]["estado"])
                        if paso_actual == 0
                        else int(trayectoria_activa[paso_actual - 1]["siguiente_estado"])
                    )
                    _, _, taxi_pasajero, taxi_destino = decodificar_estado_taxi(st_actual_taxi)
                    tcol1.info(f"Pasajero actual: **{UBICACIONES_PASAJERO_TAXI[taxi_pasajero]}**")
                    tcol2.info(f"Destino actual: **{DESTINOS_TAXI[taxi_destino]}**")

        # Área visual principal (en pantallas <= 1024px se apila limpiamente por CSS)
        col_mapa, col_info = st.columns([2.9, 1.5])
        placeholder_mapa = col_mapa.empty()
        placeholder_info = col_info.empty()
        placeholder_prog = st.empty()

        def _render_vista_paso(
            snap_obj: Dict[str, Any],
            tray_obj: List[Dict[str, Any]],
            paso_k: int,
            modo_eval_flag: bool,
        ) -> None:
            ep_num = int(snap_obj["episodio"])
            if meta["nombre"] == "taxi":
                pas_vis, dest_vis = taxi_pasajero, taxi_destino
                if sincronizar_taxi and tray_obj:
                    st_k = (
                        int(tray_obj[0]["estado"])
                        if paso_k == 0
                        else int(tray_obj[paso_k - 1]["siguiente_estado"])
                    )
                    _, _, pas_vis, dest_vis = decodificar_estado_taxi(st_k)
                titulo_fig = (
                    f"{meta['id_entorno']} · Ep. {ep_num} · Paso {paso_k}/{len(tray_obj)} "
                    f"(Pas={pas_vis}, Dest={dest_vis})"
                )
                fig_cur = dibujar_cuadricula_taxi(
                    Q_matriz=snap_obj["Q"],
                    V_vector=snap_obj["V"],
                    politica=snap_obj["politica"],
                    meta=meta,
                    pasajero=pas_vis,
                    destino=dest_vis,
                    titulo=titulo_fig,
                    mostrar_valores=mostrar_valores,
                    mostrar_flechas=mostrar_flechas,
                    trayectoria=tray_obj,
                    paso_anim=paso_k,
                )
            else:
                etq_eps = "ε = 0,000 (voraz)" if modo_eval_flag else f"ε = {snap_obj['epsilon']:.3f}"
                titulo_fig = (
                    f"{meta['id_entorno']} · Ep. {ep_num} · Paso {paso_k}/{len(tray_obj)} ({etq_eps})"
                )
                fig_cur = dibujar_cuadricula_estandar(
                    Q_matriz=snap_obj["Q"],
                    V_vector=snap_obj["V"],
                    politica=snap_obj["politica"],
                    meta=meta,
                    titulo=titulo_fig,
                    modo_mapa=modo_mapa,
                    mostrar_valores=mostrar_valores,
                    mostrar_flechas=mostrar_flechas,
                    trayectoria=tray_obj,
                    paso_anim=paso_k,
                )
            placeholder_mapa.pyplot(fig_cur, use_container_width=True)
            plt.close(fig_cur)

            with placeholder_info.container(border=True):
                if snap_obj["exito"]:
                    badge_cls, badge_txt = "sim-badge-ok", "Éxito en meta"
                elif snap_obj["terminado"]:
                    badge_cls, badge_txt = "sim-badge-err", "Trampa / Hoyo"
                elif snap_obj["truncado"]:
                    badge_cls, badge_txt = "sim-badge-warn", "Truncado"
                else:
                    badge_cls, badge_txt = "sim-badge-info", "Finalizado"

                st.markdown(
                    f"**Episodio {ep_num} (`historial_`)** &nbsp; "
                    f"<span class='sim-badge {badge_cls}'>{badge_txt}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div class="detail-grid">
                        <div class="detail-item"><span class="d-lbl">Recompensa ep.</span><span class="d-val">{snap_obj['recompensa_total']:.2f}</span></div>
                        <div class="detail-item"><span class="d-lbl">Pasos ep.</span><span class="d-val">{snap_obj['pasos']}</span></div>
                        <div class="detail-item"><span class="d-lbl">ε del episodio</span><span class="d-val">{snap_obj['epsilon']:.4f}</span></div>
                        <div class="detail-item"><span class="d-lbl">Trayectoria</span><span class="d-val">{'Voraz (ε=0)' if modo_eval_flag else 'Entren. (ε-voraz)'}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Transición en el paso actual**")
                if paso_k == 0 or not tray_obj:
                    st.caption("Paso 0: el agente inicia en el estado de partida antes de ejecutar su primera acción.")
                else:
                    tr = tray_obj[paso_k - 1]
                    rec_acum = sum(float(p["recompensa"]) for p in tray_obj[:paso_k])
                    a_idx = int(tr["accion"])
                    a_nom = meta["nombres_acciones"][a_idx]
                    a_simb = meta["simbolos_acciones"][a_idx]
                    taxi_row_html = ""
                    if meta["nombre"] == "taxi":
                        tf, tc, tpas, tdest = decodificar_estado_taxi(int(tr["siguiente_estado"]))
                        taxi_row_html = (
                            f"<div class='detail-item' style='grid-column:span 2;'>"
                            f"<span class='d-lbl'>Taxi decodificado</span>"
                            f"<span class='d-val'>f={tf}, c={tc}, pas={tpas}, dest={tdest}</span></div>"
                        )
                    st.markdown(
                        f"""
                        <div class="detail-grid">
                            <div class="detail-item"><span class="d-lbl">Paso</span><span class="d-val">{tr['paso']} / {len(tray_obj)}</span></div>
                            <div class="detail-item"><span class="d-lbl">Transición</span><span class="d-val">s={tr['estado']} → s'={tr['siguiente_estado']}</span></div>
                            <div class="detail-item"><span class="d-lbl">Acción aₜ</span><span class="d-val">{a_idx}: {a_nom} ({a_simb})</span></div>
                            <div class="detail-item"><span class="d-lbl">Recompensa rₜ₊₁</span><span class="d-val">{tr['recompensa']:+.2f}</span></div>
                            <div class="detail-item"><span class="d-lbl">Acumulado</span><span class="d-val">{rec_acum:+.2f}</span></div>
                            <div class="detail-item"><span class="d-lbl">Term / Trunc</span><span class="d-val">{'Sí' if tr['terminado'] else 'No'} / {'Sí' if tr['truncado'] else 'No'}</span></div>
                            {taxi_row_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.caption(
                    "Leyenda: `A`/`T+` = posición del agente; `·` = acciones empatadas en Q; "
                    "`*` = empate parcial (desempate por menor índice en `historial_`)."
                )

        if animar_episodios:
            indices_anim = np.linspace(0, len(episodios_disp) - 1, num=min(24, len(episodios_disp)), dtype=int)
            indices_anim = sorted(set(int(i) for i in indices_anim))
            barra_p = placeholder_prog.progress(0, text="Animando evolución de episodios...")
            for idx_anim, i_snap in enumerate(indices_anim, start=1):
                sn_i = agente.historial_[i_snap]
                tray_i = sn_i["trayectoria"]
                _render_vista_paso(sn_i, tray_i, len(tray_i), modo_eval_flag=False)
                barra_p.progress(idx_anim / len(indices_anim), text=f"Episodio {sn_i['episodio']} / {episodios_disp[-1]}")
                time.sleep(velocidad_ms / 1000.0)
            placeholder_prog.empty()
        elif reproducir_tray and max_paso_tray > 0:
            salto = 1 if max_paso_tray <= 45 else max(1, max_paso_tray // 40)
            sec_pasos = list(range(0, max_paso_tray + 1, salto))
            if sec_pasos[-1] != max_paso_tray:
                sec_pasos.append(max_paso_tray)
            barra_p = placeholder_prog.progress(0, text="Animando recorrido del agente...")
            for idx_k, k in enumerate(sec_pasos, start=1):
                _render_vista_paso(snap, trayectoria_activa, k, modo_eval_flag=es_modo_eval)
                barra_p.progress(idx_k / len(sec_pasos), text=f"Paso {k} / {max_paso_tray}")
                time.sleep(velocidad_ms / 1000.0)
            placeholder_prog.empty()
        else:
            _render_vista_paso(snap, trayectoria_activa, paso_actual, modo_eval_flag=es_modo_eval)

        with st.expander("📋 Ver tabla completa de la trayectoria activa"):
            if trayectoria_activa:
                df_tray = pd.DataFrame(trayectoria_activa)
                df_tray["accion_nombre"] = df_tray["accion"].map(
                    lambda a: f"{meta['nombres_acciones'][int(a)]} ({meta['simbolos_acciones'][int(a)]})"
                )
                st.dataframe(df_tray, use_container_width=True, hide_index=True)
            else:
                st.info("No hay pasos registrados en esta trayectoria.")

    # ==================== TAB 2: CURVAS DE APRENDIZAJE ====================
    with tab2:
        st.subheader("Evolución del entrenamiento y convergencia", anchor=False)
        ventana_mm = st.slider(
            "Ventana de media móvil (episodios)",
            min_value=1,
            max_value=min(100, max(1, len(agente.recompensas_por_episodio_))),
            value=min(20, max(1, len(agente.recompensas_por_episodio_) // 5)),
        )
        fig_curvas = dibujar_curvas_aprendizaje(
            agente=agente,
            delta_q_serie=sim["delta_q_serie"],
            episodio_actual=ep_seleccionado,
            ventana=ventana_mm,
            meta=meta,
        )
        st.pyplot(fig_curvas, use_container_width=True)
        plt.close(fig_curvas)

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card"><div class="kpi-label">Recompensa media global</div><div class="kpi-value">{float(np.mean(agente.recompensas_por_episodio_)):.2f}</div></div>
                <div class="kpi-card"><div class="kpi-label">Pasos medios entrenamiento</div><div class="kpi-value">{float(np.mean(agente.pasos_por_episodio_)):.1f}</div></div>
                <div class="kpi-card"><div class="kpi-label">ε final alcanzado</div><div class="kpi-value">{agente.epsilon_actual_:.4f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==================== TAB 3: COMPARACIÓN CON VI ====================
    with tab3:
        st.subheader("Contraste contra Referencia Teórica: Iteración de Valores (Reto adicional)", anchor=False)
        if vi_ref is None:
            st.info(
                "Activa **Calcular Iteración de Valores (VI)** en las opciones avanzadas de la barra lateral "
                "y vuelve a entrenar."
            )
        else:
            if not vi_ref["convergio"]:
                st.warning(
                    f"Iteración de Valores alcanzó el límite ({vi_ref['iteraciones']} iteraciones) "
                    "sin converger bajo θ=1e-8 (posible con γ=1,0 en entornos con ciclos de costo 0). "
                    "Prueba con γ ≤ 0,99 para garantizar contracción estricta de Bellman."
                )

            metricas_vi = calcular_metricas_vi(
                Q_snap=snap["Q"],
                V_snap=snap["V"],
                pol_snap=snap["politica"],
                vi_ref=vi_ref,
                meta=meta,
            )
            brecha_lbl = "Brecha |V(s₀) − V*(s₀)|" if metricas_vi["brecha_s0"] is not None else "Error ‖V − V*‖∞"
            brecha_val = (
                f"{metricas_vi['brecha_s0']:.4f}"
                if metricas_vi["brecha_s0"] is not None
                else f"{metricas_vi['error_inf']:.4f}"
            )
            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card"><div class="kpi-label">Iteraciones VI</div><div class="kpi-value">{vi_ref['iteraciones']}</div><div class="kpi-sub">δ={vi_ref['delta_final']:.1e}</div></div>
                    <div class="kpi-card"><div class="kpi-label">Coincidencia exacta π vs. π*</div><div class="kpi-value">{metricas_vi['pct_coincidencia_exacta']:.1f} %</div><div class="kpi-sub">{metricas_vi['coincidencias_exactas']}/{metricas_vi['n_activos']} estados</div></div>
                    <div class="kpi-card"><div class="kpi-label">Acciones con valor óptimo</div><div class="kpi-value">{metricas_vi['pct_valor_optimo']:.1f} %</div><div class="kpi-sub">{metricas_vi['coincidencias_valor_optimo']}/{metricas_vi['n_activos']} estados</div></div>
                    <div class="kpi-card"><div class="kpi-label">{brecha_lbl}</div><div class="kpi-value">{brecha_val}</div><div class="kpi-sub">MAE={metricas_vi['error_mae']:.4f}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            esp = obtener_celdas_especiales_dict(meta)
            discrepancias = {
                s
                for s in range(meta["n_estados"])
                if not estado_es_especial_no_transitable(s, esp)
                and int(snap["politica"][s]) != int(vi_ref["politica"][s])
            }

            if meta["nombre"] == "taxi":
                vt1, vt2 = st.columns(2)
                p_vi = vt1.selectbox(
                    "Pasajero para comparar proyección 5×5",
                    options=list(range(5)),
                    format_func=lambda i: UBICACIONES_PASAJERO_TAXI[i],
                    key="vi_taxi_pas",
                )
                d_vi = vt2.selectbox(
                    "Destino para comparar proyección 5×5",
                    options=list(range(4)),
                    format_func=lambda i: DESTINOS_TAXI[i],
                    index=1,
                    key="vi_taxi_dest",
                )
                fig_ql = dibujar_cuadricula_taxi(
                    snap["Q"], snap["V"], snap["politica"], meta, p_vi, d_vi,
                    titulo=f"Q-Learning (Episodio {ep_seleccionado})",
                    discrepancias=discrepancias,
                )
                fig_vi = dibujar_cuadricula_taxi(
                    vi_ref["Q"], vi_ref["V"], vi_ref["politica"], meta, p_vi, d_vi,
                    titulo="Referencia óptima · Iteración de Valores (V*, π*)",
                )
            else:
                fig_ql = dibujar_cuadricula_estandar(
                    snap["Q"], snap["V"], snap["politica"], meta,
                    titulo=f"Q-Learning · Ep. {ep_seleccionado} (borde rojo = difiere de π*)",
                    discrepancias=discrepancias,
                )
                fig_vi = dibujar_cuadricula_estandar(
                    vi_ref["Q"], vi_ref["V"], vi_ref["politica"], meta,
                    titulo="Referencia óptima · Iteración de Valores (V*, π*)",
                )

            # En CliffWalking (4x12 muy ancho), apilar verticalmente evita aplastar las 12 columnas
            if meta["nombre"] == "cliff_walking":
                st.pyplot(fig_ql, use_container_width=True)
                st.pyplot(fig_vi, use_container_width=True)
            else:
                col_ql, col_vi = st.columns(2)
                col_ql.pyplot(fig_ql, use_container_width=True)
                col_vi.pyplot(fig_vi, use_container_width=True)
            plt.close(fig_ql)
            plt.close(fig_vi)

    # ==================== TAB 4: INSPECTOR DE TABLA Q ====================
    with tab4:
        st.subheader(
            f"Inspector de la Tabla Q · Episodio {ep_seleccionado} "
            f"({meta['n_estados']} × {meta['n_acciones']} = {agente.contar_parametros()} parámetros)",
            anchor=False,
        )
        ic1, ic2 = st.columns([1.4, 2.4])
        with ic1:
            with st.container(border=True):
                estado_sel = int(
                    st.number_input(
                        f"Seleccionar estado s (0 a {meta['n_estados'] - 1})",
                        min_value=0,
                        max_value=meta["n_estados"] - 1,
                        value=int(meta["celdas_especiales"].get("inicio", [0])[0])
                        if meta["celdas_especiales"].get("inicio")
                        else 0,
                        step=1,
                    )
                )
                fila_q = snap["Q"][estado_sel]
                mejor_a = int(snap["politica"][estado_sel])
                if meta["nombre"] == "taxi":
                    tf, tc, tpas, tdest = decodificar_estado_taxi(estado_sel)
                    sub_estado = f"fila={tf}, col={tc}, pas={tpas}, dest={tdest}"
                    st.info(f"Decodificación Taxi-v3: **{sub_estado}**")
                else:
                    fil, col = divmod(estado_sel, meta["forma_cuadricula"][1])
                    sub_estado = f"fila={fil}, col={col}"
                    st.info(f"Coordenada en cuadrícula: **({fil}, {col})**")

                st.markdown(
                    f"- **V({estado_sel}) = max Q:** `{float(np.max(fila_q)):.4f}`\n"
                    f"- **Acción voraz:** `{mejor_a}` "
                    f"({meta['nombres_acciones'][mejor_a]} `{meta['simbolos_acciones'][mejor_a]}`)"
                )
                if estado_tiene_empate_maximo(fila_q):
                    st.warning("Múltiples acciones empatan en el valor máximo Q para este estado.")

        with ic2:
            fig_barras = dibujar_barras_q_estado(
                fila_q=fila_q,
                nombres_acciones=meta["nombres_acciones"],
                simbolos_acciones=meta["simbolos_acciones"],
                estado=estado_sel,
                subtitulo=sub_estado,
            )
            st.pyplot(fig_barras, use_container_width=True)
            plt.close(fig_barras)

        columnas_q = [
            f"a={i} {nom} ({simb})"
            for i, (nom, simb) in enumerate(zip(meta["nombres_acciones"], meta["simbolos_acciones"]))
        ]
        df_q = pd.DataFrame(snap["Q"], columns=columnas_q)
        df_q.insert(0, "Estado", np.arange(meta["n_estados"]))
        df_q["V(s)"] = snap["V"]
        df_q["Política π(s)"] = [
            f"{int(a)}: {meta['simbolos_acciones'][int(a)]}" for a in snap["politica"]
        ]
        st.dataframe(df_q.round(4), use_container_width=True, height=340, hide_index=True)

        csv_bytes = df_q.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇ Descargar tabla Q (episodio {ep_seleccionado}) en CSV",
            data=csv_bytes,
            file_name=f"tabla_q_{meta['nombre']}_ep{ep_seleccionado}.csv",
            mime="text/csv",
        )

    # ==================== TAB 5: EJEMPLO A MANO (C2 · 3x3) ====================
    with tab5:
        st.subheader("Traza controlada del Ejemplo Resuelto a Mano (C2 y C4 · Cuadrícula 3×3)", anchor=False)
        st.markdown(
            "Reproduce exactamente los **3 episodios controlados** de C2 "
            "(`α = 0,5`, `γ = 0,9`, `Q₀ = 0`, secuencias `[1,1,2,2]`, `[1,1,2,2]` y `[1,2]`) "
            "invocando directamente `Cuadricula3x3()` y `AgenteQLearning.actualizar_q()`."
        )

        traza_c2 = construir_traza_ejemplo_c2()
        paso_c2 = st.slider(
            "Transición de la traza manual (0 = inicial, 10 = matriz final verificada)",
            min_value=0,
            max_value=len(traza_c2) - 1,
            value=len(traza_c2) - 1,
        )
        reg = traza_c2[paso_c2]

        c2_col1, c2_col2 = st.columns([1.6, 1.8])
        with c2_col1:
            fig_c2 = dibujar_cuadricula_estandar(
                Q_matriz=reg["Q"],
                V_vector=reg["V"],
                politica=reg["politica"],
                meta=reg["meta"],
                titulo=f"Cuadricula3x3 · Paso global {paso_c2}/10 (Ep. {reg['episodio']})",
                modo_mapa="Q_triangulos",
                mostrar_valores=True,
                mostrar_flechas=True,
                estado_resaltado=reg["siguiente_estado"],
                figsize=(5.4, 4.5),
            )
            st.pyplot(fig_c2, use_container_width=True)
            plt.close(fig_c2)

        with c2_col2:
            with st.container(border=True):
                st.markdown(f"**{reg['descripcion']}**")
                if paso_c2 == 0:
                    st.info("Tabla Q inicializada completamente en 0,000 (36 parámetros).")
                else:
                    a_nom = reg["meta"]["nombres_acciones"][reg["accion"]]
                    a_simb = reg["meta"]["simbolos_acciones"][reg["accion"]]
                    termino_fut = "0 (terminal)" if reg["terminado"] else f"0,9 × {reg['max_q_sig']:.3f}"
                    st.markdown(
                        f"""
                        <div class="detail-grid">
                            <div class="detail-item"><span class="d-lbl">Episodio / Paso</span><span class="d-val">Ep. {reg['episodio']} · Paso {reg['paso_ep']}</span></div>
                            <div class="detail-item"><span class="d-lbl">Transición</span><span class="d-val">s={reg['estado']} → s'={reg['siguiente_estado']}</span></div>
                            <div class="detail-item"><span class="d-lbl">Acción</span><span class="d-val">{reg['accion']}: {a_nom} ({a_simb})</span></div>
                            <div class="detail-item"><span class="d-lbl">Recompensa / Term</span><span class="d-val">{reg['recompensa']:+.1f} / {'Sí' if reg['terminado'] else 'No'}</span></div>
                            <div class="detail-item"><span class="d-lbl">Objetivo TD</span><span class="d-val">{reg['recompensa']:.2f} + {termino_fut}</span></div>
                            <div class="detail-item"><span class="d-lbl">Error TD (δₜ)</span><span class="d-val">{reg['error_td']:+.3f}</span></div>
                            <div class="detail-item" style="grid-column:span 2;"><span class="d-lbl">Actualización exacta</span><span class="d-val">Q({reg['estado']}, {reg['accion']}): {reg['q_antes']:.3f} → {reg['q_despues']:.3f}</span></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                df_c2 = pd.DataFrame(
                    reg["Q"][[0, 1, 2, 5]],
                    index=["s=0", "s=1", "s=2", "s=5"],
                    columns=["a=0 (↑)", "a=1 (→)", "a=2 (↓)", "a=3 (←)"],
                )
                st.markdown("**Filas actualizadas de la matriz Q (Tabla C2):**")
                st.dataframe(df_c2.round(3), use_container_width=True)


if __name__ == "__main__":
    main()
