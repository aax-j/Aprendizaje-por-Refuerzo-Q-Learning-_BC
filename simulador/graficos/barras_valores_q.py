# Gráfico de barras horizontales para inspeccionar los valores Q(s, a) de un estado.

from __future__ import annotations

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np


def dibujar_barras_q_estado(
    fila_q: np.ndarray,
    nombres_acciones: Tuple[str, ...],
    simbolos_acciones: Tuple[str, ...],
    estado: int,
    subtitulo: str = "",
) -> plt.Figure:
    """Grafica Q(s, a) para cada acción de un estado destacando el máximo en verde."""
    etiquetas = [
        f"{i}: {nom} ({simb})"
        for i, (nom, simb) in enumerate(zip(nombres_acciones, simbolos_acciones))
    ]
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
        ax.text(
            pos_x,
            barra.get_y() + barra.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    fig.tight_layout()
    return fig
