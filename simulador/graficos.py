# Renderizadores Matplotlib para cuadrículas, proyección Taxi-v3, curvas y barras Q(s, a).

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from simulador.configuracion import PARADAS_TAXI
from simulador.motor import (
    codificar_estado_taxi,
    decodificar_estado_taxi,
    estado_es_especial_no_transitable,
    estado_tiene_empate_maximo,
    estado_tiene_empate_total,
    extraer_paredes_taxi,
    obtener_celdas_especiales_dict,
)
from src.modelo_propio import AgenteQLearning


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
