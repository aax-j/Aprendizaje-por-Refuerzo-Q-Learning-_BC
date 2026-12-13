# Pestaña 3 del simulador: Contraste lado a lado contra Iteración de Valores (VI).

from __future__ import annotations

from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import streamlit as st

from simulador.graficos.mapa_cuadricula_q_v import dibujar_cuadricula_estandar
from simulador.graficos.mapa_taxi_5x5 import dibujar_cuadricula_taxi
from simulador.logica.metricas_comparacion_vi_c4 import (
    calcular_metricas_vi,
    estado_es_especial_no_transitable,
    obtener_celdas_especiales_dict,
)
from simulador.logica.presets_experimentos_c5 import (
    DESTINOS_TAXI,
    UBICACIONES_PASAJERO_TAXI,
)


def renderizar_vista_comparacion_vi(
    snap: Dict[str, Any],
    ep_seleccionado: int,
    vi_ref: Optional[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    """Renderiza el contraste entre la política aprendida y la referencia óptima (V*, pi*)."""
    st.subheader(
        "Contraste contra Referencia Teórica: Iteración de Valores (Reto adicional)",
        anchor=False,
    )
    if vi_ref is None:
        st.info(
            "Activa **Calcular Iteración de Valores (VI)** en las opciones avanzadas de la barra lateral "
            "y vuelve a entrenar."
        )
        return

    if not vi_ref["convergio"]:
        st.warning(
            f"Iteración de Valores alcanzó el límite ({vi_ref['iteraciones']} iteraciones) "
            "sin converger bajo θ=1e-8 (posible con γ=1,0 en entornos con ciclos de costo 0). "
            "Prueba con γ ≤ 0,99 para garantizar contracción estricta de Bellman."
        )

    metricas_vi = calcular_metricas_vi(
        Q_snap=snap["Q"],
        V_snap=snap["V"],
        pol_snap=snap["politica"],
        vi_ref=vi_ref,
        meta=meta,
    )
    brecha_lbl = (
        "Brecha |V(s₀) − V*(s₀)|"
        if metricas_vi["brecha_s0"] is not None
        else "Error ‖V − V*‖∞"
    )
    brecha_val = (
        f"{metricas_vi['brecha_s0']:.4f}"
        if metricas_vi["brecha_s0"] is not None
        else f"{metricas_vi['error_inf']:.4f}"
    )
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Iteraciones VI</div><div class="kpi-value">{vi_ref['iteraciones']}</div><div class="kpi-sub">δ={vi_ref['delta_final']:.1e}</div></div>
            <div class="kpi-card"><div class="kpi-label">Coincidencia exacta π vs. π*</div><div class="kpi-value">{metricas_vi['pct_coincidencia_exacta']:.1f} %</div><div class="kpi-sub">{metricas_vi['coincidencias_exactas']}/{metricas_vi['n_activos']} estados</div></div>
            <div class="kpi-card"><div class="kpi-label">Acciones con valor óptimo</div><div class="kpi-value">{metricas_vi['pct_valor_optimo']:.1f} %</div><div class="kpi-sub">{metricas_vi['coincidencias_valor_optimo']}/{metricas_vi['n_activos']} estados</div></div>
            <div class="kpi-card"><div class="kpi-label">{brecha_lbl}</div><div class="kpi-value">{brecha_val}</div><div class="kpi-sub">MAE={metricas_vi['error_mae']:.4f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    esp = obtener_celdas_especiales_dict(meta)
    discrepancias = {
        s
        for s in range(meta["n_estados"])
        if not estado_es_especial_no_transitable(s, esp)
        and int(snap["politica"][s]) != int(vi_ref["politica"][s])
    }

    if meta["nombre"] == "taxi":
        vt1, vt2 = st.columns(2)
        p_vi = vt1.selectbox(
            "Pasajero para comparar proyección 5×5",
            options=list(range(5)),
            format_func=lambda i: UBICACIONES_PASAJERO_TAXI[i],
            key="vi_taxi_pas",
        )
        d_vi = vt2.selectbox(
            "Destino para comparar proyección 5×5",
            options=list(range(4)),
            format_func=lambda i: DESTINOS_TAXI[i],
            index=1,
            key="vi_taxi_dest",
        )
        fig_ql = dibujar_cuadricula_taxi(
            snap["Q"],
            snap["V"],
            snap["politica"],
            meta,
            p_vi,
            d_vi,
            titulo=f"Q-Learning (Episodio {ep_seleccionado})",
            discrepancias=discrepancias,
        )
        fig_vi = dibujar_cuadricula_taxi(
            vi_ref["Q"],
            vi_ref["V"],
            vi_ref["politica"],
            meta,
            p_vi,
            d_vi,
            titulo="Referencia óptima · Iteración de Valores (V*, π*)",
        )
    else:
        fig_ql = dibujar_cuadricula_estandar(
            snap["Q"],
            snap["V"],
            snap["politica"],
            meta,
            titulo=f"Q-Learning · Ep. {ep_seleccionado} (borde rojo = difiere de π*)",
            discrepancias=discrepancias,
        )
        fig_vi = dibujar_cuadricula_estandar(
            vi_ref["Q"],
            vi_ref["V"],
            vi_ref["politica"],
            meta,
            titulo="Referencia óptima · Iteración de Valores (V*, π*)",
        )

    # En CliffWalking (4x12 muy ancho), apilar verticalmente evita aplastar las 12 columnas
    if meta["nombre"] == "cliff_walking":
        st.pyplot(fig_ql, use_container_width=True)
        st.pyplot(fig_vi, use_container_width=True)
    else:
        col_ql, col_vi = st.columns(2)
        col_ql.pyplot(fig_ql, use_container_width=True)
        col_vi.pyplot(fig_vi, use_container_width=True)
    plt.close(fig_ql)
    plt.close(fig_vi)
