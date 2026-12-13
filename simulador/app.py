# Simulador Interactivo Paso a Paso — Q-Learning Tabular (Grupo 3 · C6 / E4)
# Responsable: Persona 5 (Allison Jaramillo)
#
# Orquestador liviano en Streamlit que delega en los submódulos orientados a los
# entregables (`logica/`, `graficos/`, `interfaz/`), consumiendo directamente
# `AgenteQLearning`, `iteracion_de_valores` (`src/modelo_propio.py`) y los entornos
# offline (`datos/entornos.py`), SIN duplicar lógica matemática de Q-Learning.

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# Resolver la raíz del repositorio antes de importar paquetes del proyecto.
RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

from simulador.interfaz.estado_sesion_y_callbacks import (  # noqa: E402
    asegurar_claves_condicionales,
    inicializar_widget_defaults,
    recolectar_config_actual,
)
from simulador.interfaz.estilos_y_tarjetas_kpi import (  # noqa: E402
    CSS_RESPONSIVO_OFFLINE,
    renderizar_encabezado,
    renderizar_kpis_responsivos,
)
from simulador.interfaz.panel_controles_hiperparametros import (  # noqa: E402
    renderizar_panel_controles,
)
from simulador.interfaz.vista_comparacion_optimo_vi import (  # noqa: E402
    renderizar_vista_comparacion_vi,
)
from simulador.interfaz.vista_cuadricula_animacion import (  # noqa: E402
    renderizar_vista_cuadricula,
)
from simulador.interfaz.vista_curvas_aprendizaje import (  # noqa: E402
    renderizar_vista_curvas,
)
from simulador.interfaz.vista_ejemplo_a_mano_c2 import (  # noqa: E402
    renderizar_vista_ejemplo_c2,
)
from simulador.interfaz.vista_inspector_tabla_q import (  # noqa: E402
    renderizar_vista_inspector_q,
)
from simulador.logica.ejecucion_modelo_propio_c3 import (  # noqa: E402
    ejecutar_simulacion_completa,
)
from src.modelo_propio import AgenteQLearning  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="Simulador Interactivo · Q-Learning (Grupo 3)",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="auto",
        menu_items={},
    )
    st.markdown(CSS_RESPONSIVO_OFFLINE, unsafe_allow_html=True)

    inicializar_widget_defaults()
    asegurar_claves_condicionales()

    entrenar_solicitado = renderizar_panel_controles()
    cfg_actual = recolectar_config_actual()

    hay_cambios_pendientes = (
        "simulacion" in st.session_state
        and st.session_state["simulacion"]["config"] != cfg_actual
    )

    if "simulacion" not in st.session_state or entrenar_solicitado:
        with st.spinner(
            "Entrenando AgenteQLearning (modelo propio) y generando historial_..."
        ):
            sim = ejecutar_simulacion_completa(cfg_actual)
            st.session_state["simulacion"] = sim
            st.session_state["ep_sel"] = sim["episodios_disponibles"][-1]
            st.session_state["paso_anim"] = 0
            hay_cambios_pendientes = False

    sim = st.session_state["simulacion"]
    agente: AgenteQLearning = sim["agente"]
    meta: Dict[str, Any] = sim["meta"]
    vi_ref: Optional[Dict[str, Any]] = sim["vi_ref"]
    eval_res: Dict[str, Any] = sim["eval_res"]
    episodios_disp: List[int] = sim["episodios_disponibles"]
    cfg_run: Dict[str, Any] = sim["config"]

    # ---------------------- BARRA SUPERIOR MÍNIMA (RERUN + CLEAR CACHE) ----------------------
    util_esp, util_rerun, util_cache = st.columns([5.6, 1.15, 1.35])
    with util_esp:
        st.empty()
    if util_rerun.button("🔄 Rerun", use_container_width=True, key="btn_util_rerun"):
        st.rerun()
    if util_cache.button(
        "🧹 Clear cache", use_container_width=True, key="btn_util_clear_cache"
    ):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state.pop("simulacion", None)
        st.session_state["paso_anim"] = 0
        st.rerun()

    renderizar_encabezado(meta, cfg_run)

    if hay_cambios_pendientes:
        wcol1, wcol2 = st.columns([4.2, 1.3])
        wcol1.warning(
            "Hay cambios pendientes en la configuración de la barra lateral. "
            "Ejecuta el entrenamiento para actualizar las gráficas."
        )
        if wcol2.button(
            "▶ Aplicar y entrenar",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Entrenando AgenteQLearning con la nueva configuración..."):
                sim = ejecutar_simulacion_completa(cfg_actual)
                st.session_state["simulacion"] = sim
                st.session_state["ep_sel"] = sim["episodios_disponibles"][-1]
                st.session_state["paso_anim"] = 0
                st.rerun()

    renderizar_kpis_responsivos(agente, eval_res, sim)

    # ---------------------- PESTAÑAS PRINCIPALES ----------------------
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
        ep_seleccionado, snap = renderizar_vista_cuadricula(
            agente=agente,
            meta=meta,
            eval_res=eval_res,
            episodios_disp=episodios_disp,
        )
    with tab2:
        renderizar_vista_curvas(
            agente=agente,
            delta_q_serie=sim["delta_q_serie"],
            episodio_actual=ep_seleccionado,
            meta=meta,
        )
    with tab3:
        renderizar_vista_comparacion_vi(
            snap=snap,
            ep_seleccionado=ep_seleccionado,
            vi_ref=vi_ref,
            meta=meta,
        )
    with tab4:
        renderizar_vista_inspector_q(
            agente=agente,
            snap=snap,
            ep_seleccionado=ep_seleccionado,
            meta=meta,
        )
    with tab5:
        renderizar_vista_ejemplo_c2()


if __name__ == "__main__":
    main()
