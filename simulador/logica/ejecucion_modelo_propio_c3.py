# Ejecución del modelo propio (C3): orquesta llamadas a AgenteQLearning,
# iteracion_de_valores y la fábrica offline de entornos sin duplicar fórmulas.

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from datos.entornos import crear_entorno, obtener_metadatos_entorno
from src.modelo_propio import AgenteQLearning, iteracion_de_valores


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
