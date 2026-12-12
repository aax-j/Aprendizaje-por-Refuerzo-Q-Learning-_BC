# Puente de ejecución y análisis entre el simulador, `src/modelo_propio.py` y `datos/entornos.py`.
# No duplica ninguna ecuación matemática de Q-Learning ni de Iteración de Valores.

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

from datos.entornos import (
    Cuadricula3x3,
    crear_entorno,
    obtener_metadatos_entorno,
)
from simulador.configuracion import construir_kwargs_entorno
from src.modelo_propio import (
    AgenteQLearning,
    iteracion_de_valores,
)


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
    brecha_s0 = (
        float(abs(V_snap[int(inicio_lista[0])] - V_opt[int(inicio_lista[0])]))
        if inicio_lista
        else None
    )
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
