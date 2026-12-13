# Pestaña 2 del simulador: Curvas de aprendizaje sincronizadas y KPIs globales.

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from simulador.graficos.curvas_aprendizaje import dibujar_curvas_aprendizaje
from src.modelo_propio import AgenteQLearning


def renderizar_vista_curvas(
    agente: AgenteQLearning,
    delta_q_serie: List[Tuple[int, float]],
    episodio_actual: int,
    meta: Dict[str, Any],
) -> None:
    """Renderiza los 4 paneles de evolución del entrenamiento y métricas globales."""
    st.subheader("Evolución del entrenamiento y convergencia", anchor=False)
    ventana_mm = st.slider(
        "Ventana de media móvil (episodios)",
        min_value=1,
        max_value=min(100, max(1, len(agente.recompensas_por_episodio_))),
        value=min(20, max(1, len(agente.recompensas_por_episodio_) // 5)),
    )
    fig_curvas = dibujar_curvas_aprendizaje(
        agente=agente,
        delta_q_serie=delta_q_serie,
        episodio_actual=episodio_actual,
        ventana=ventana_mm,
        meta=meta,
    )
    st.pyplot(fig_curvas, use_container_width=True)
    plt.close(fig_curvas)

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Recompensa media global</div><div class="kpi-value">{float(np.mean(agente.recompensas_por_episodio_)):.2f}</div></div>
            <div class="kpi-card"><div class="kpi-label">Pasos medios entrenamiento</div><div class="kpi-value">{float(np.mean(agente.pasos_por_episodio_)):.1f}</div></div>
            <div class="kpi-card"><div class="kpi-label">ε final alcanzado</div><div class="kpi-value">{agente.epsilon_actual_:.4f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
