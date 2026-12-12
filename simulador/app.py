# Simulador Interactivo Paso a Paso — Q-Learning Tabular (Grupo 3 · C6 / E4)
# Responsable: Persona 5 (Allison Jaramillo)
#
# Punto de entrada único (ejecutable con un solo comando):
#     .\.venv\Scripts\python.exe -m streamlit run simulador/app.py
#
# Orquesta los módulos especializados dentro de `simulador/`:
#   - `configuracion.py`: constantes, valores base y escenarios preconfigurados
#   - `estilos.py`: CSS responsivo offline, barra utilitaria, encabezado y KPIs
#   - `estado.py`: gestión de `st.session_state` y callbacks instantáneos
#   - `motor.py`: puente hacia `src/modelo_propio.py` y `datos/entornos.py`
#   - `graficos.py`: renderizadores Matplotlib (cuadrículas, Taxi-v3, curvas, barras)
#   - `vistas.py`: barra lateral y las 5 pestañas interactivas

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# Resolver la raíz del repositorio independientemente del directorio de arranque.
RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

from simulador.estado import (  # noqa: E402
    asegurar_claves_condicionales,
    inicializar_widget_defaults,
    recolectar_config_actual,
)
from simulador.estilos import (  # noqa: E402
    aplicar_estilos,
    render_barra_utilidades,
    render_encabezado,
    render_kpis_responsivos,
)
from simulador.motor import ejecutar_simulacion_completa  # noqa: E402
from simulador.vistas import (  # noqa: E402
    render_sidebar,
    render_tab_comparacion_vi,
    render_tab_cuadricula,
    render_tab_curvas,
    render_tab_ejemplo_c2,
    render_tab_inspector_q,
)
from src.modelo_propio import AgenteQLearning  # noqa: E402


def _ejecutar_y_guardar(cfg: Dict[str, Any], mensaje: str) -> Dict[str, Any]:
    with st.spinner(mensaje):
        sim = ejecutar_simulacion_completa(cfg)
        st.session_state["simulacion"] = sim
        st.session_state["ep_sel"] = sim["episodios_disponibles"][-1]
        st.session_state["paso_anim"] = 0
        return sim


def main() -> None:
    st.set_page_config(
        page_title="Simulador Interactivo · Q-Learning (Grupo 3)",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="auto",
        menu_items={},
    )
    aplicar_estilos()
    inicializar_widget_defaults()
    asegurar_claves_condicionales()

    solicito_entrenar = render_sidebar()
    cfg_actual = recolectar_config_actual()

    hay_cambios_pendientes = (
        "simulacion" in st.session_state
        and st.session_state["simulacion"]["config"] != cfg_actual
    )

    if "simulacion" not in st.session_state or solicito_entrenar:
        _ejecutar_y_guardar(
            cfg_actual,
            "Entrenando AgenteQLearning (modelo propio) y generando historial_...",
        )
        hay_cambios_pendientes = False

    sim = st.session_state["simulacion"]
    agente: AgenteQLearning = sim["agente"]
    meta: Dict[str, Any] = sim["meta"]
    vi_ref: Optional[Dict[str, Any]] = sim["vi_ref"]
    eval_res: Dict[str, Any] = sim["eval_res"]
    episodios_disp: List[int] = sim["episodios_disponibles"]

    render_barra_utilidades()
    render_encabezado(meta, sim["config"])

    if hay_cambios_pendientes:
        wcol1, wcol2 = st.columns([4.2, 1.3])
        wcol1.warning(
            "Hay cambios pendientes en la configuración de la barra lateral. "
            "Ejecuta el entrenamiento para actualizar las gráficas."
        )
        if wcol2.button("▶ Aplicar y entrenar", type="primary", use_container_width=True):
            _ejecutar_y_guardar(
                cfg_actual,
                "Entrenando AgenteQLearning con la nueva configuración...",
            )
            st.rerun()

    render_kpis_responsivos(agente, eval_res, sim)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🗺️ Cuadrícula y Animación",
            "📈 Curvas de Aprendizaje",
            "🎯 Comparación con Óptimo (VI)",
            "🔍 Inspector de Tabla Q",
            "📝 Ejemplo a Mano (C2 · 3×3)",
        ]
    )

    with tab1:
        ep_seleccionado, snap = render_tab_cuadricula(
            agente, meta, eval_res, episodios_disp
        )
    with tab2:
        render_tab_curvas(agente, sim["delta_q_serie"], ep_seleccionado, meta)
    with tab3:
        render_tab_comparacion_vi(snap, vi_ref, ep_seleccionado, meta)
    with tab4:
        render_tab_inspector_q(agente, snap, ep_seleccionado, meta)
    with tab5:
        render_tab_ejemplo_c2()


if __name__ == "__main__":
    main()
