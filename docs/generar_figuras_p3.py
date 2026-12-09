# Generador reproducible de figuras (Persona 3: Metodología CRISP-ML(Q) y Verificación C4).
# Ejecutar desde la raíz del repositorio:
#     .\.venv\Scripts\python.exe docs\generar_figuras_p3.py

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

from datos.entornos import Cuadricula3x3, crear_entorno, obtener_metadatos_entorno
from src.modelo_propio import AgenteQLearning, iteracion_de_valores

DIR_FIGURAS = RAIZ / "informe" / "figuras"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def generar_figura_crisp_mlq() -> Path:
    """Genera el diagrama del ciclo de vida CRISP-ML(Q) adaptado al Grupo 3."""
    fig, ax = plt.subplots(figsize=(8.0, 4.7), dpi=300)
    ax.set_xlim(-0.1, 11.2)
    ax.set_ylim(0.2, 6.45)
    ax.axis("off")

    ax.text(
        5.55,
        6.12,
        "Ciclo CRISP-ML(Q) adaptado al Grupo 3 · Q-Learning tabular",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
    )

    fases = [
        # (x, y, titulo, cuerpo, compuerta, color_borde, color_cabecera)
        (
            0.95,
            3.65,
            "1. Comprensión",
            "C1–C2: uso, MDP,\nBellman y ejemplo 3×3",
            "Q: orden C1 → C2",
            "#1D4ED8",
            "#DBEAFE",
        ),
        (
            4.30,
            3.65,
            "2. Entornos offline",
            "Cuadricula3x3 y\nGymnasium local",
            "Q: 100 % offline",
            "#0369A1",
            "#E0F2FE",
        ),
        (
            7.65,
            3.65,
            "3. Modelo propio",
            "C3: AgenteQLearning\ne Iteración de Valores",
            "Q: solo NumPy (AST)",
            "#0F766E",
            "#CCFBF1",
        ),
        (
            7.65,
            0.75,
            "4. Evaluación",
            "C4 (42 tests) +\nC5 (10 semillas)",
            "Q: 100 % pytest",
            "#047857",
            "#D1FAE5",
        ),
        (
            4.30,
            0.75,
            "5. Despliegue",
            "C6: Simulador Streamlit\ny demo (< 2 min)",
            "Q: 1 comando (E4)",
            "#B45309",
            "#FEF3C7",
        ),
        (
            0.95,
            0.75,
            "6. Monitoreo y cierre",
            "E1–E3: LaTeX IEEE,\nGit (E2) y defensa",
            "Q: 6 commits reales",
            "#4338CA",
            "#E0E7FF",
        ),
    ]

    w, h = 2.82, 1.88
    for x, y, titulo, cuerpo, compuerta, col_borde, col_cab in fases:
        tarjeta = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=col_borde,
            facecolor="#FFFFFF",
            zorder=2,
        )
        ax.add_patch(tarjeta)

        cabecera = FancyBboxPatch(
            (x + 0.05, y + h - 0.50),
            w - 0.10,
            0.46,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0,
            facecolor=col_cab,
            zorder=3,
        )
        ax.add_patch(cabecera)

        ax.text(
            x + w / 2,
            y + h - 0.27,
            titulo,
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color="#0F172A",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + 0.92,
            cuerpo,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#1E293B",
            linespacing=1.28,
            zorder=4,
        )

        badge = FancyBboxPatch(
            (x + 0.12, y + 0.12),
            w - 0.24,
            0.34,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0.8,
            edgecolor=col_borde,
            facecolor=col_cab,
            zorder=3,
        )
        ax.add_patch(badge)
        ax.text(
            x + w / 2,
            y + 0.29,
            compuerta,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#0F172A",
            zorder=4,
        )

    def flecha(p1: tuple[float, float], p2: tuple[float, float], punteada: bool = False) -> None:
        estilo = "--" if punteada else "-"
        color = "#4338CA" if punteada else "#334155"
        arr = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            linestyle=estilo,
            linewidth=1.6,
            color=color,
            zorder=5,
        )
        ax.add_patch(arr)

    # Flujo serpenteante: 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> (ciclo QA) -> 1
    ym_top = 3.65 + h / 2
    ym_bot = 0.75 + h / 2
    flecha((0.95 + w + 0.08, ym_top), (4.30 - 0.08, ym_top))
    flecha((4.30 + w + 0.08, ym_top), (7.65 - 0.08, ym_top))
    flecha((7.65 + w / 2, 3.65 - 0.08), (7.65 + w / 2, 0.75 + h + 0.08))
    flecha((7.65 - 0.08, ym_bot), (4.30 + w + 0.08, ym_bot))
    flecha((4.30 - 0.08, ym_bot), (0.95 + w + 0.08, ym_bot))

    # Retorno iterativo de QA (6 -> 1 por la izquierda)
    flecha((0.95 - 0.06, ym_bot), (0.42, ym_bot), punteada=True)
    ax.plot([0.42, 0.42], [ym_bot, ym_top], linestyle="--", linewidth=1.6, color="#4338CA")
    flecha((0.42, ym_top), (0.95 - 0.08, ym_top), punteada=True)
    ax.text(
        0.22,
        (ym_top + ym_bot) / 2,
        "Iteración y control QA",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#4338CA",
    )

    salida = DIR_FIGURAS / "fig_crisp_mlq_ciclo.png"
    fig.savefig(salida, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return salida


def generar_figura_verificacion_3x3() -> Path:
    """Genera la visualización de 2 paneles para C4 en Cuadricula3x3."""
    env_c2 = Cuadricula3x3()
    ag_c2 = AgenteQLearning(
        alpha=0.5, gamma=0.9, epsilon=0.0, desempate="primero", random_state=0
    )
    ag_c2.inicializar_tabla_q(9, 4, valor_inicial=0.0)
    try:
        for seq in ([1, 1, 2, 2], [1, 1, 2, 2], [1, 2]):
            s, _ = env_c2.reset()
            for a in seq:
                s_sig, r, term, trunc, _ = env_c2.step(a)
                ag_c2.actualizar_q(s, a, r, s_sig, term)
                s = s_sig
                if term or trunc:
                    break
    finally:
        env_c2.close()

    env_conv = Cuadricula3x3()
    try:
        ref = iteracion_de_valores(env_conv, gamma=0.9, theta=1e-10)
        ag_conv = AgenteQLearning(
            alpha=0.5,
            gamma=0.9,
            epsilon=0.2,
            epsilon_min=0.01,
            epsilon_decay=0.98,
            desempate="primero",
            random_state=42,
        )
        ag_conv.entrenar(env_conv, episodios=300)
        v_aprendido = ag_conv.valores_estado().reshape(3, 3)
        pol_aprendida = ag_conv.politica(desempate="primero").reshape(3, 3)
        simbolos = env_conv.simbolos_acciones
    finally:
        env_conv.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8), dpi=300)

    # --- Panel (a): Traza controlada C2 ---
    q_c2 = ag_c2.Q_
    ax1.set_xlim(0, 3)
    ax1.set_ylim(3, 0)
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title("(a) Traza controlada C2 (3 episodios)", fontsize=9.8, fontweight="bold", pad=8)

    textos_c2 = {
        0: ("S · Inicio", f"→ {q_c2[0, 1]:.3f}", "#EFF6FF", "#1D4ED8"),
        1: (f"→ {q_c2[1, 1]:.3f}", f"↓ {q_c2[1, 2]:.3f}", "#F8FAFC", "#334155"),
        2: ("", f"↓ +{q_c2[2, 2]:.3f}", "#E0F2FE", "#0369A1"),
        3: ("", "Q = 0.000", "#F8FAFC", "#64748B"),
        4: ("P · Trampa", "r = −10", "#FEE2E2", "#B91C1C"),
        5: ("", f"↓ +{q_c2[5, 2]:.3f}", "#CCFBF1", "#0F766E"),
        6: ("", "Q = 0.000", "#F8FAFC", "#64748B"),
        7: ("", "Q = 0.000", "#F8FAFC", "#64748B"),
        8: ("G · Meta", "r = +10", "#DCFCE7", "#15803D"),
    }

    for s in range(9):
        f, c = divmod(s, 3)
        linea1, linea2, bg, fg = textos_c2[s]
        rect = Rectangle((c, f), 1, 1, facecolor=bg, edgecolor="#475569", linewidth=1.1)
        ax1.add_patch(rect)
        ax1.text(c + 0.07, f + 0.15, f"s={s}", fontsize=7.3, color="#475569", ha="left", va="top")
        if linea1:
            ax1.text(
                c + 0.50,
                f + 0.44,
                linea1,
                fontsize=8.3,
                fontweight="bold" if s in (0, 4, 8) else "normal",
                color=fg,
                ha="center",
                va="center",
            )
            ax1.text(
                c + 0.50,
                f + 0.72,
                linea2,
                fontsize=8.4,
                fontweight="bold",
                color="#B91C1C" if s == 1 else fg,
                ha="center",
                va="center",
            )
        else:
            ax1.text(
                c + 0.50,
                f + 0.56,
                linea2,
                fontsize=8.6,
                fontweight="bold" if s in (2, 5) else "normal",
                color=fg,
                ha="center",
                va="center",
            )

    # --- Panel (b): Convergencia tras 300 episodios ---
    valores_no_term = np.array([v_aprendido[divmod(s, 3)] for s in range(9) if s not in (4, 8)])
    vmin = float(np.floor(valores_no_term.min()))
    vmax = float(np.ceil(valores_no_term.max()))
    cmap = plt.get_cmap("YlGnBu")
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    ax2.set_xlim(0, 3)
    ax2.set_ylim(3, 0)
    ax2.set_aspect("equal")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title(
        f"(b) Convergencia 300 ep. · V(0)={v_aprendido[0, 0]:.2f} (VI: {ref['V'][0]:.2f})",
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )

    for s in range(9):
        f, c = divmod(s, 3)
        if s == 4:
            bg, fg = "#FEE2E2", "#991B1B"
            ax2.add_patch(Rectangle((c, f), 1, 1, facecolor=bg, edgecolor="#475569", linewidth=1.1))
            ax2.text(c + 0.07, f + 0.15, f"s={s}", fontsize=7.3, color=fg, ha="left", va="top")
            ax2.text(c + 0.5, f + 0.55, "P\nTrampa", fontsize=8.8, fontweight="bold", color=fg, ha="center", va="center")
            continue
        if s == 8:
            bg, fg = "#DCFCE7", "#166534"
            ax2.add_patch(Rectangle((c, f), 1, 1, facecolor=bg, edgecolor="#475569", linewidth=1.1))
            ax2.text(c + 0.07, f + 0.15, f"s={s}", fontsize=7.3, color=fg, ha="left", va="top")
            ax2.text(c + 0.5, f + 0.55, "G\nMeta", fontsize=8.8, fontweight="bold", color=fg, ha="center", va="center")
            continue

        val = float(v_aprendido[f, c])
        rgba = cmap(norm(val))
        luminancia = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        fg = "#FFFFFF" if luminancia < 0.52 else "#0F172A"

        ax2.add_patch(Rectangle((c, f), 1, 1, facecolor=rgba, edgecolor="#475569", linewidth=1.1))
        ax2.text(c + 0.07, f + 0.15, f"s={s}", fontsize=7.3, color=fg, ha="left", va="top")
        flecha_pol = simbolos[int(pol_aprendida[f, c])]
        ax2.text(c + 0.50, f + 0.48, flecha_pol, fontsize=18.0, fontweight="bold", color=fg, ha="center", va="center")
        ax2.text(c + 0.50, f + 0.80, f"V={val:.2f}", fontsize=8.0, fontweight="bold", color=fg, ha="center", va="center")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.048, pad=0.04)
    cbar.set_label("Valor de estado V(s)", fontsize=8.3)
    cbar.ax.tick_params(labelsize=7.6)

    fig.tight_layout(w_pad=1.6)
    salida = DIR_FIGURAS / "fig_verificacion_3x3.png"
    fig.savefig(salida, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return salida


def generar_figura_parametros_entornos() -> Path:
    """Genera el gráfico comparativo de parámetros |S| x |A| verificados por entorno."""
    especificaciones = [
        ("cuadricula_3x3", "Cuadricula3x3"),
        ("frozen_lake_determinista", "FrozenLake-v1"),
        ("cliff_walking", "CliffWalking-v0"),
        ("taxi", "Taxi-v3"),
    ]

    etiquetas = []
    parametros = []
    detalles = []
    for clave, etiqueta in especificaciones:
        env = crear_entorno(clave)
        try:
            meta = obtener_metadatos_entorno(env)
            ag = AgenteQLearning(random_state=0)
            ag.inicializar_tabla_q(meta["n_estados"], meta["n_acciones"])
            n_params = ag.contar_parametros()
            etiquetas.append(etiqueta)
            parametros.append(n_params)
            detalles.append(f"{n_params:,}".replace(",", " ") + f"  ({meta['n_estados']}×{meta['n_acciones']})")
        finally:
            env.close()

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=300)
    y_pos = np.arange(len(etiquetas))
    colores = ["#38BDF8", "#0EA5E9", "#0284C7", "#1E3A8A"]

    barras = ax.barh(y_pos, parametros, height=0.56, color=colores, edgecolor="#0F172A", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xlim(10, 22000)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(etiquetas, fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Parámetros aprendibles |S| × |A| (escala logarítmica)", fontsize=9.0, color="#0F172A")
    ax.set_title("Crecimiento verificado de la tabla Q por entorno", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(axis="x", which="major", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for barra, texto in zip(barras, detalles):
        ancho = barra.get_width()
        ax.text(
            ancho * 1.15,
            barra.get_y() + barra.get_height() / 2,
            texto,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    fig.tight_layout()
    salida = DIR_FIGURAS / "fig_parametros_entornos.png"
    fig.savefig(salida, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return salida


def main() -> None:
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    rutas = [
        generar_figura_crisp_mlq(),
        generar_figura_verificacion_3x3(),
        generar_figura_parametros_entornos(),
    ]
    for ruta in rutas:
        print(f"Generada: {ruta.relative_to(RAIZ)} ({ruta.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
