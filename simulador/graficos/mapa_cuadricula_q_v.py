# Renderizado Matplotlib de cuadrículas estándar: mapa de calor V(s),
# descomposición Q(s, a) en cuatro triángulos, flechas de política y trayectoria animada.

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from simulador.logica.metricas_comparacion_vi_c4 import (
    estado_es_especial_no_transitable,
    estado_tiene_empate_maximo,
    estado_tiene_empate_total,
    obtener_celdas_especiales_dict,
)


def color_texto_contraste(rgba: Tuple[float, float, float, float]) -> str:
    """Devuelve color de texto oscuro o claro según la luminancia del fondo."""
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
    """Dibuja una cuadrícula 2D con valores, política y recorrido opcional del agente."""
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
        s
        for s in range(meta["n_estados"])
        if not estado_es_especial_no_transitable(s, esp)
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
                    patches.Rectangle(
                        (x0, y0), 1, 1, facecolor="#15803d", edgecolor="white", lw=1.4
                    )
                )
                ax.text(
                    c,
                    f - 0.12,
                    "G",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=tam_flecha + 1,
                    fontweight="bold",
                )
                ax.text(
                    c,
                    f + 0.24,
                    "Meta",
                    ha="center",
                    va="center",
                    color="#dcfce7",
                    fontsize=max(5.8, tam_val - 0.6),
                )
                continue

            if s in esp["trampa"]:
                ax.add_patch(
                    patches.Rectangle(
                        (x0, y0), 1, 1, facecolor="#b91c1c", edgecolor="white", lw=1.4
                    )
                )
                ax.text(
                    c,
                    f - 0.12,
                    "P",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=tam_flecha + 1,
                    fontweight="bold",
                )
                ax.text(
                    c,
                    f + 0.24,
                    "Trampa",
                    ha="center",
                    va="center",
                    color="#fee2e2",
                    fontsize=max(5.8, tam_val - 0.6),
                )
                continue

            if s in esp["hoyos"]:
                ax.add_patch(
                    patches.Rectangle(
                        (x0, y0), 1, 1, facecolor="#1e293b", edgecolor="white", lw=1.4
                    )
                )
                ax.text(
                    c,
                    f - 0.08,
                    "H",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=tam_flecha + 0.5,
                    fontweight="bold",
                )
                if columnas <= 4:
                    ax.text(
                        c,
                        f + 0.24,
                        "Hoyo",
                        ha="center",
                        va="center",
                        color="#cbd5e1",
                        fontsize=max(6.0, tam_val - 0.8),
                    )
                continue

            if s in esp["acantilado"]:
                ax.add_patch(
                    patches.Rectangle(
                        (x0, y0), 1, 1, facecolor="#1e293b", edgecolor="white", lw=1.2
                    )
                )
                ax.text(
                    c,
                    f,
                    "C",
                    ha="center",
                    va="center",
                    color="#f87171",
                    fontsize=tam_flecha,
                    fontweight="bold",
                )
                continue

            if s in esp["obstaculo"]:
                ax.add_patch(
                    patches.Rectangle(
                        (x0, y0),
                        1,
                        1,
                        facecolor="#475569",
                        edgecolor="white",
                        lw=1.4,
                        hatch="///",
                    )
                )
                ax.text(
                    c,
                    f,
                    "#",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=tam_flecha,
                    fontweight="bold",
                )
                continue

            # Celda transitable activa
            if modo_mapa == "Q_triangulos" and len(mapa_triangulos_dir) == 4:
                poligonos = {
                    "arriba": ([(x0, y0), (x0 + 1, y0), (c, f)], (c, f - 0.30)),
                    "derecha": (
                        [(x0 + 1, y0), (x0 + 1, y0 + 1), (c, f)],
                        (c + 0.30, f),
                    ),
                    "abajo": ([(x0, y0 + 1), (x0 + 1, y0 + 1), (c, f)], (c, f + 0.30)),
                    "izquierda": ([(x0, y0), (x0, y0 + 1), (c, f)], (c - 0.30, f)),
                }
                for direccion, (pts, (tx, ty)) in poligonos.items():
                    idx_a = mapa_triangulos_dir[direccion]
                    q_val = float(Q_matriz[s, idx_a])
                    rgba = cmap(norm(q_val))
                    ax.add_patch(
                        patches.Polygon(
                            pts, closed=True, facecolor=rgba, edgecolor="#e2e8f0", lw=0.6
                        )
                    )
                    if mostrar_valores and columnas <= 12:
                        ax.text(
                            tx,
                            ty,
                            f"{q_val:.1f}" if columnas > 4 else f"{q_val:.2f}",
                            ha="center",
                            va="center",
                            fontsize=max(4.8, tam_val - 1.8),
                            color=color_texto_contraste(rgba),
                        )
                ax.add_patch(
                    patches.Rectangle(
                        (x0, y0), 1, 1, fill=False, edgecolor="white", lw=1.2
                    )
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
                        bbox=dict(
                            boxstyle="circle,pad=0.11",
                            facecolor="white",
                            edgecolor="#94a3b8",
                            alpha=0.88,
                        ),
                    )
            else:
                v_val = float(V_vector[s])
                rgba = cmap(norm(v_val))
                txt_color = color_texto_contraste(rgba)
                ax.add_patch(
                    patches.Rectangle(
                        (x0, y0), 1, 1, facecolor=rgba, edgecolor="white", lw=1.2
                    )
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
                        flecha_txt = simbolos[int(politica[s])] + (
                            "*" if empate_max else ""
                        )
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
                    bbox=dict(
                        boxstyle="round,pad=0.11",
                        facecolor="#dbeafe",
                        edgecolor="#1d4ed8",
                        lw=0.8,
                    ),
                )

            if discrepancias is not None and s in discrepancias:
                ax.add_patch(
                    patches.Rectangle(
                        (x0 + 0.03, y0 + 0.03),
                        0.94,
                        0.94,
                        fill=False,
                        edgecolor="#dc2626",
                        lw=2.2,
                        ls="--",
                    )
                )
            if estado_resaltado is not None and s == estado_resaltado:
                ax.add_patch(
                    patches.Rectangle(
                        (x0 + 0.04, y0 + 0.04),
                        0.92,
                        0.92,
                        fill=False,
                        edgecolor="#f59e0b",
                        lw=2.5,
                    )
                )

    # Superposición de trayectoria y marcador del agente (sin tapar la letra central de la celda)
    if trayectoria is not None and paso_anim is not None:
        inicio_s = (
            list(esp["inicio"])[0]
            if esp["inicio"]
            else (int(trayectoria[0]["estado"]) if trayectoria else 0)
        )
        pasos_visibles = trayectoria[:paso_anim]
        estados_recorridos = [inicio_s] + [
            int(p["siguiente_estado"]) for p in pasos_visibles
        ]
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
    cbar.set_label(
        "Q(s, a)" if modo_mapa == "Q_triangulos" else "V(s) = max Q(s, a)", fontsize=8.3
    )
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    return fig
