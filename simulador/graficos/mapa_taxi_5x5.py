# Renderizado Matplotlib de la proyección 5x5 condicionada por (pasajero, destino) en Taxi-v3.

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from simulador.graficos.mapa_cuadricula_q_v import color_texto_contraste
from simulador.logica.metricas_comparacion_vi_c4 import estado_tiene_empate_total
from simulador.logica.presets_experimentos_c5 import PARADAS_TAXI
from simulador.logica.proyeccion_entorno_taxi import (
    codificar_estado_taxi,
    decodificar_estado_taxi,
    extraer_paredes_taxi,
)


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
    """Dibuja la proyección 5x5 de Taxi-v3 con paredes internas, paradas y taxi animado."""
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
            txt_color = color_texto_contraste(rgba)
            x0, y0 = c - 0.5, f - 0.5

            ax.add_patch(
                patches.Rectangle(
                    (x0, y0), 1, 1, facecolor=rgba, edgecolor="#e2e8f0", lw=1.0
                )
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
                    patches.Rectangle(
                        (x0 + 0.04, y0 + 0.04),
                        0.92,
                        0.92,
                        fill=False,
                        edgecolor="#dc2626",
                        lw=2.0,
                        ls="--",
                    )
                )

    for pf, pc in paredes:
        ax.plot(
            [pc + 0.5, pc + 0.5], [pf - 0.5, pf + 0.5], color="#0f172a", lw=4.0, zorder=6
        )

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
            bbox=dict(
                boxstyle="round,pad=0.14", facecolor=color_p, edgecolor="white", lw=0.8
            ),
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
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="#fde047",
                edgecolor="#854d0e",
                lw=0.8,
            ),
            zorder=7,
        )

    if trayectoria is not None and paso_anim is not None and len(trayectoria) > 0:
        pasos_vis = trayectoria[:paso_anim]
        estados_rec = [int(trayectoria[0]["estado"])] + [
            int(p["siguiente_estado"]) for p in pasos_vis
        ]
        coords_taxi = [decodificar_estado_taxi(s_i) for s_i in estados_rec]
        if len(coords_taxi) >= 2:
            xs = [c_i for _, c_i, _, _ in coords_taxi]
            ys = [f_i for f_i, _, _, _ in coords_taxi]
            ax.plot(xs, ys, color="#f97316", lw=2.1, ls="--", alpha=0.88, zorder=8)
        tf, tc, tpas, _ = coords_taxi[-1]
        color_taxi = "#16a34a" if tpas == 4 else "#f97316"
        ax.add_patch(
            patches.Rectangle(
                (tc - 0.47, tf - 0.47),
                0.94,
                0.94,
                fill=False,
                edgecolor=color_taxi,
                lw=2.8,
                zorder=8,
            )
        )
        # Insignia T / T+ en esquina superior derecha para no cubrir el símbolo central (P/D/flecha)
        bx, by = tc + 0.30, tf - 0.30
        ax.scatter(
            [bx], [by], s=175, color=color_taxi, edgecolor="white", lw=1.6, zorder=9
        )
        ax.text(
            bx,
            by,
            "T+" if tpas == 4 else "T",
            ha="center",
            va="center",
            color="white",
            fontsize=7.6,
            fontweight="bold",
            zorder=10,
        )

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
