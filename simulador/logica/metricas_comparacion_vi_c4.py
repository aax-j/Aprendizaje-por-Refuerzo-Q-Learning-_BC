# Análisis visual sobre snapshots y métricas de comparación contra Iteración de Valores (C4).

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def obtener_celdas_especiales_dict(meta: Dict[str, Any]) -> Dict[str, set]:
    """Normaliza las listas de celdas especiales de un entorno a conjuntos."""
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
    """Indica si el estado corresponde a meta, trampa, hoyo, acantilado u obstáculo."""
    return (
        estado in esp["meta"]
        or estado in esp["trampa"]
        or estado in esp["hoyos"]
        or estado in esp["acantilado"]
        or estado in esp["obstaculo"]
    )


def estado_tiene_empate_total(fila_q: np.ndarray) -> bool:
    """Retorna True si todas las acciones del estado comparten prácticamente igual valor Q."""
    return bool(np.ptp(fila_q) <= 1e-12)


def estado_tiene_empate_maximo(fila_q: np.ndarray) -> bool:
    """Retorna True si más de una acción empata en el valor máximo Q(s, a)."""
    max_val = float(np.max(fila_q))
    return bool(np.sum(np.abs(fila_q - max_val) <= 1e-12) > 1)


def calcular_metricas_vi(
    Q_snap: np.ndarray,
    V_snap: np.ndarray,
    pol_snap: np.ndarray,
    vi_ref: Dict[str, Any],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Calcula coincidencias de política y brechas numéricas frente a (V*, pi*) de VI."""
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
        "q_diff_inf": float(
            np.max(np.abs(Q_snap[estados_activos] - Q_opt[estados_activos]))
        ),
    }
