# Renderizado Matplotlib de las 4 curvas de aprendizaje sincronizadas con el episodio activo.

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.modelo_propio import AgenteQLearning


def dibujar_curvas_aprendizaje(
    agente: AgenteQLearning,
    delta_q_serie: List[Tuple[int, float]],
    episodio_actual: int,
    ventana: int,
    meta: Dict[str, Any],
) -> plt.Figure:
    """Genera los 4 subgráficos de evolución: recompensa, pasos, epsilon y ||ΔQ||∞."""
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
    ax.axvline(
        episodio_actual, color="#dc2626", ls=":", lw=1.5, label=f"Ep. {episodio_actual}"
    )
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
    ax.set_title(
        "(c) Evolución de la tasa de exploración (ε)", fontsize=9.4, fontweight="bold"
    )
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
        ax.text(
            0.5,
            0.5,
            "Se requieren ≥ 2 capturas\nen historial_.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_title(
        "(d) Cambio máximo de tabla Q entre capturas", fontsize=9.4, fontweight="bold"
    )
    ax.set_xlabel("Episodio")
    ax.set_ylabel("‖ΔQ‖∞")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig
