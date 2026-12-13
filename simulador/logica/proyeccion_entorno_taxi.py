# Utilidades de proyección espacial 5x5 (encode/decode y paredes) para Taxi-v3.

from __future__ import annotations

from typing import Any, List, Tuple

import streamlit as st

from datos.entornos import crear_entorno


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
    """Decodifica un entero [0, 499] en (fila, col, pasajero, destino)."""
    env_taxi = _obtener_env_taxi_auxiliar()
    f, c, pas, dest = env_taxi.unwrapped.decode(int(estado))
    return int(f), int(c), int(pas), int(dest)


def codificar_estado_taxi(fila: int, col: int, pasajero: int, destino: int) -> int:
    """Codifica (fila, col, pasajero, destino) en el índice de estado de Taxi-v3."""
    env_taxi = _obtener_env_taxi_auxiliar()
    return int(env_taxi.unwrapped.encode(int(fila), int(col), int(pasajero), int(destino)))
