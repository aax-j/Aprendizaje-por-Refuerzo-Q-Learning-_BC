# Pestaña 5 del simulador: Traza interactiva del Ejemplo Resuelto a Mano (C2 y C4 · 3x3).

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from simulador.graficos.mapa_cuadricula_q_v import dibujar_cuadricula_estandar
from simulador.logica.traza_ejemplo_a_mano_c2 import construir_traza_ejemplo_c2


def renderizar_vista_ejemplo_c2() -> None:
    """Renderiza las 10 transiciones verificadas del ejemplo resuelto a mano en 3x3."""
    st.subheader(
        "Traza controlada del Ejemplo Resuelto a Mano (C2 y C4 · Cuadrícula 3×3)",
        anchor=False,
    )
    st.markdown(
        "Reproduce exactamente los **3 episodios controlados** de C2 "
        "(`α = 0,5`, `γ = 0,9`, `Q₀ = 0`, secuencias `[1,1,2,2]`, `[1,1,2,2]` y `[1,2]`) "
        "invocando directamente `Cuadricula3x3()` y `AgenteQLearning.actualizar_q()`."
    )

    traza_c2 = construir_traza_ejemplo_c2()
    paso_c2 = st.slider(
        "Transición de la traza manual (0 = inicial, 10 = matriz final verificada)",
        min_value=0,
        max_value=len(traza_c2) - 1,
        value=len(traza_c2) - 1,
    )
    reg = traza_c2[paso_c2]

    c2_col1, c2_col2 = st.columns([1.6, 1.8])
    with c2_col1:
        fig_c2 = dibujar_cuadricula_estandar(
            Q_matriz=reg["Q"],
            V_vector=reg["V"],
            politica=reg["politica"],
            meta=reg["meta"],
            titulo=f"Cuadricula3x3 · Paso global {paso_c2}/10 (Ep. {reg['episodio']})",
            modo_mapa="Q_triangulos",
            mostrar_valores=True,
            mostrar_flechas=True,
            estado_resaltado=reg["siguiente_estado"],
            figsize=(5.4, 4.5),
        )
        st.pyplot(fig_c2, use_container_width=True)
        plt.close(fig_c2)

    with c2_col2:
        with st.container(border=True):
            st.markdown(f"**{reg['descripcion']}**")
            if paso_c2 == 0:
                st.info("Tabla Q inicializada completamente en 0,000 (36 parámetros).")
            else:
                a_nom = reg["meta"]["nombres_acciones"][reg["accion"]]
                a_simb = reg["meta"]["simbolos_acciones"][reg["accion"]]
                termino_fut = (
                    "0 (terminal)"
                    if reg["terminado"]
                    else f"0,9 × {reg['max_q_sig']:.3f}"
                )
                st.markdown(
                    f"""
                    <div class="detail-grid">
                        <div class="detail-item"><span class="d-lbl">Episodio / Paso</span><span class="d-val">Ep. {reg['episodio']} · Paso {reg['paso_ep']}</span></div>
                        <div class="detail-item"><span class="d-lbl">Transición</span><span class="d-val">s={reg['estado']} → s'={reg['siguiente_estado']}</span></div>
                        <div class="detail-item"><span class="d-lbl">Acción</span><span class="d-val">{reg['accion']}: {a_nom} ({a_simb})</span></div>
                        <div class="detail-item"><span class="d-lbl">Recompensa / Term</span><span class="d-val">{reg['recompensa']:+.1f} / {'Sí' if reg['terminado'] else 'No'}</span></div>
                        <div class="detail-item"><span class="d-lbl">Objetivo TD</span><span class="d-val">{reg['recompensa']:.2f} + {termino_fut}</span></div>
                        <div class="detail-item"><span class="d-lbl">Error TD (δₜ)</span><span class="d-val">{reg['error_td']:+.3f}</span></div>
                        <div class="detail-item" style="grid-column:span 2;"><span class="d-lbl">Actualización exacta</span><span class="d-val">Q({reg['estado']}, {reg['accion']}): {reg['q_antes']:.3f} → {reg['q_despues']:.3f}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            df_c2 = pd.DataFrame(
                reg["Q"][[0, 1, 2, 5]],
                index=["s=0", "s=1", "s=2", "s=5"],
                columns=["a=0 (↑)", "a=1 (→)", "a=2 (↓)", "a=3 (←)"],
            )
            st.markdown("**Filas actualizadas de la matriz Q (Tabla C2):**")
            st.dataframe(df_c2.round(3), use_container_width=True)
