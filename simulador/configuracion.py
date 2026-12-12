# Configuración base, constantes de entornos y escenarios preconfigurados (C2 / C5 / Defensa).

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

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
