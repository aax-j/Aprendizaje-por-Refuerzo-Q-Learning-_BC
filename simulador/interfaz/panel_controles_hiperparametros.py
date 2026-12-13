# Barra lateral de controles de entorno, hiperparámetros, semilla y ejecución (C6).

from __future__ import annotations

import streamlit as st

from simulador.interfaz.estado_sesion_y_callbacks import (
    on_entorno_change,
    on_preset_change,
    restablecer_defaults_entorno,
)
from simulador.logica.presets_experimentos_c5 import (
    OPCIONES_ENTORNO,
    PRESETS_ESCENARIOS,
)


def renderizar_panel_controles() -> bool:
    """Dibuja la barra lateral completa y retorna True si el usuario solicitó entrenar."""
    with st.sidebar:
        st.header("Configuración", anchor=False)
        st.caption("Grupo 3 · Q-Learning desde cero (100 % offline)")

        # Botón principal visible arriba también para acceso rápido sin scroll
        btn_entrenar_top = st.button(
            "▶ Entrenar / Ejecutar simulación",
            type="primary",
            use_container_width=True,
            key="btn_entrenar_top",
        )

        st.selectbox(
            "Escenario preconfigurado (C2 / C5 / Defensa)",
            options=list(PRESETS_ESCENARIOS.keys()),
            key="ui_preset",
            on_change=on_preset_change,
        )
        preset_info = PRESETS_ESCENARIOS.get(st.session_state["ui_preset"])
        if preset_info and "nota" in preset_info:
            st.info(preset_info["nota"])

        st.subheader("1. Entorno MDP", anchor=False)
        st.selectbox(
            "Entorno offline",
            options=list(OPCIONES_ENTORNO.keys()),
            format_func=lambda k: OPCIONES_ENTORNO[k],
            key="ui_entorno",
            on_change=on_entorno_change,
        )

        if st.session_state["ui_entorno"] == "frozen_lake":
            st.checkbox(
                "Hielo resbaladizo (is_slippery · estocástico)",
                key="ui_is_slippery",
            )
            st.selectbox(
                "Tamaño del mapa FrozenLake",
                options=["4x4", "8x8"],
                key="ui_map_name",
            )
        elif st.session_state["ui_entorno"] == "cuadricula_3x3":
            with st.expander("Opciones de Cuadrícula 3×3"):
                st.checkbox("Dinámica estocástica", key="ui_es_estoc_3x3")
                if st.session_state.get("ui_es_estoc_3x3", False):
                    st.slider(
                        "Probabilidad de éxito",
                        min_value=0.40,
                        max_value=1.00,
                        step=0.05,
                        key="ui_prob_exito_3x3",
                    )
                st.number_input("Recompensa por paso", step=0.5, key="ui_r_paso_3x3")
                st.number_input("Recompensa en meta (G)", step=1.0, key="ui_r_meta_3x3")
                st.number_input(
                    "Recompensa en trampa (P)", step=1.0, key="ui_r_trampa_3x3"
                )
                st.multiselect(
                    "Estados obstáculo (#)",
                    options=[1, 2, 3, 5, 6, 7],
                    key="ui_obs_3x3",
                )

        st.subheader("2. Hiperparámetros", anchor=False)
        st.slider("Tasa de aprendizaje (α)", 0.01, 1.00, step=0.01, key="ui_alpha")
        st.slider("Factor de descuento (γ)", 0.00, 1.00, step=0.01, key="ui_gamma")
        st.slider("Exploración inicial (ε₀)", 0.00, 1.00, step=0.01, key="ui_epsilon")

        st.selectbox(
            "Decaimiento de ε",
            options=["ninguno", "exponencial", "lineal"],
            key="ui_tipo_decaimiento",
        )
        if st.session_state["ui_tipo_decaimiento"] != "ninguno":
            st.slider(
                "Piso mínimo (ε_min)", 0.00, 1.00, step=0.01, key="ui_epsilon_min"
            )
        if st.session_state["ui_tipo_decaimiento"] == "exponencial":
            st.number_input(
                "Factor de decaimiento (d)",
                min_value=0.5000,
                max_value=1.0000,
                step=0.0010,
                format="%.4f",
                key="ui_epsilon_decay",
            )

        st.radio(
            "Desempate en argmax",
            options=["primero", "aleatorio"],
            horizontal=True,
            key="ui_desempate",
            help="En FrozenLake con recompensas dispersas (0), 'aleatorio' evita estancarse contra el borde izquierdo.",
        )

        st.subheader("3. Entrenamiento y Semilla", anchor=False)
        st.slider("Episodios", 10, 3000, step=10, key="ui_episodios")
        st.number_input(
            "Semilla (random_state)",
            min_value=0,
            max_value=99999,
            step=1,
            key="ui_seed",
        )

        with st.expander("Opciones avanzadas (pasos, Q₀, historial, VI)"):
            st.number_input(
                "Límite de pasos/episodio", 10, 500, step=10, key="ui_max_pasos"
            )
            st.number_input(
                "Valor inicial Q₀",
                min_value=-10.0,
                max_value=20.0,
                step=0.5,
                key="ui_valor_q0",
                help="Valores positivos (ej. +5.0) activan inicialización optimista.",
            )
            st.number_input(
                "Episodios evaluación voraz (ε=0)",
                1,
                200,
                step=1,
                key="ui_episodios_eval",
            )
            st.checkbox(
                "Frecuencia automática de historial_",
                key="ui_hist_cada_auto",
                help="Ajusta guardar_historial_cada según los episodios para mantener fluidez.",
            )
            if not st.session_state["ui_hist_cada_auto"]:
                st.number_input(
                    "Guardar snapshot cada N ep.",
                    1,
                    200,
                    step=1,
                    key="ui_hist_cada_manual",
                )
            st.checkbox("Calcular Iteración de Valores (VI)", key="ui_calcular_vi")

        col_sb1, col_sb2 = st.columns([1.4, 1.0])
        btn_entrenar_bot = col_sb1.button(
            "▶ Entrenar",
            type="primary",
            use_container_width=True,
            key="btn_entrenar_bot",
        )
        col_sb2.button(
            "↺ Reset",
            use_container_width=True,
            on_click=restablecer_defaults_entorno,
            help="Restablece los valores base del entorno actual.",
        )

    return bool(btn_entrenar_top or btn_entrenar_bot)
