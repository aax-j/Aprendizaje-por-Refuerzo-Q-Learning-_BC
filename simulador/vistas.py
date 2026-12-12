# Vistas modulares de Streamlit: barra lateral y las 5 pestañas interactivas.

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from simulador.configuracion import (
    DESTINOS_TAXI,
    OPCIONES_ENTORNO,
    PRESETS_ESCENARIOS,
    UBICACIONES_PASAJERO_TAXI,
)
from simulador.estado import (
    cb_cambiar_ep,
    cb_cambio_modo_tray,
    cb_ir_paso,
    cb_mover_paso,
    on_entorno_change,
    on_preset_change,
    restablecer_defaults_entorno,
)
from simulador.graficos import (
    dibujar_barras_q_estado,
    dibujar_cuadricula_estandar,
    dibujar_cuadricula_taxi,
    dibujar_curvas_aprendizaje,
)
from simulador.motor import (
    calcular_metricas_vi,
    construir_traza_ejemplo_c2,
    decodificar_estado_taxi,
    estado_es_especial_no_transitable,
    estado_tiene_empate_maximo,
    obtener_celdas_especiales_dict,
)
from src.modelo_propio import AgenteQLearning


def render_sidebar() -> bool:
    # Construye la barra lateral de controles y retorna True si se pulsó entrenar.
    with st.sidebar:
        st.header("Configuración", anchor=False)
        st.caption("Grupo 3 · Q-Learning desde cero (100 % offline)")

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
                st.number_input("Recompensa en trampa (P)", step=1.0, key="ui_r_trampa_3x3")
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
            st.slider("Piso mínimo (ε_min)", 0.00, 1.00, step=0.01, key="ui_epsilon_min")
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
            st.number_input("Límite de pasos/episodio", 10, 500, step=10, key="ui_max_pasos")
            st.number_input(
                "Valor inicial Q₀",
                min_value=-10.0,
                max_value=20.0,
                step=0.5,
                key="ui_valor_q0",
                help="Valores positivos (ej. +5.0) activan inicialización optimista.",
            )
            st.number_input("Episodios evaluación voraz (ε=0)", 1, 200, step=1, key="ui_episodios_eval")
            st.checkbox(
                "Frecuencia automática de historial_",
                key="ui_hist_cada_auto",
                help="Ajusta guardar_historial_cada según los episodios para mantener fluidez.",
            )
            if not st.session_state["ui_hist_cada_auto"]:
                st.number_input("Guardar snapshot cada N ep.", 1, 200, step=1, key="ui_hist_cada_manual")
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


def render_tab_cuadricula(
    agente: AgenteQLearning,
    meta: Dict[str, Any],
    eval_res: Dict[str, Any],
    episodios_disp: List[int],
) -> Tuple[int, Dict[str, Any]]:
    # Pestaña 1: mapa de calor, flechas, navegación de historial_ y animación paso a paso.
    if st.session_state.get("ep_sel") not in episodios_disp:
        st.session_state["ep_sel"] = episodios_disp[-1]

    with st.container(border=True):
        n1, n2, n3, n4 = st.columns([3.8, 1.0, 1.0, 1.5])
        with n1:
            ep_seleccionado = st.select_slider(
                "Episodio capturado en historial_",
                options=episodios_disp,
                key="ep_sel",
            )
        with n2:
            st.markdown("<div class='ep-btn-spacer'></div>", unsafe_allow_html=True)
            st.button(
                "◀ Ep. ant.",
                use_container_width=True,
                on_click=cb_cambiar_ep,
                args=(episodios_disp, -1),
            )
        with n3:
            st.markdown("<div class='ep-btn-spacer'></div>", unsafe_allow_html=True)
            st.button(
                "Ep. sig. ▶",
                use_container_width=True,
                on_click=cb_cambiar_ep,
                args=(episodios_disp, 1),
            )
        with n4:
            st.markdown("<div class='ep-btn-spacer'></div>", unsafe_allow_html=True)
            animar_episodios = st.button("▶ Evolución ep.", use_container_width=True)

        opt1, opt2, opt3 = st.columns([2.1, 2.3, 1.6])
        with opt1:
            if meta["nombre"] == "taxi":
                modo_mapa = "V"
                st.caption("Vista activa: Proyección 5×5 de V(s) para Taxi-v3.")
            else:
                modo_mapa_lbl = st.radio(
                    "Mapa de calor",
                    options=["V(s) = max Q", "Q(s, a) (4 triángulos)"],
                    horizontal=True,
                )
                modo_mapa = "Q_triangulos" if "triángulos" in modo_mapa_lbl else "V"
        with opt2:
            modo_tray = st.radio(
                "Trayectoria animada",
                options=[
                    "Entrenamiento (ε-voraz)",
                    "Evaluación voraz (ε=0)",
                ],
                horizontal=True,
                on_change=cb_cambio_modo_tray,
            )
        with opt3:
            c_vis1, c_vis2 = st.columns(2)
            mostrar_valores = c_vis1.checkbox("Valores", value=True)
            mostrar_flechas = c_vis2.checkbox("Flechas", value=True)

    idx_snap = episodios_disp.index(ep_seleccionado)
    snap = agente.historial_[idx_snap]
    es_modo_eval = "Evaluación" in modo_tray

    trayectoria_activa = (
        eval_res["trayectoria_ejemplo"] if es_modo_eval else snap["trayectoria"]
    )
    max_paso_tray = len(trayectoria_activa)
    if st.session_state.get("paso_anim", 0) > max_paso_tray:
        st.session_state["paso_anim"] = max_paso_tray

    with st.container(border=True):
        p_top1, p_top2 = st.columns([3.4, 1.6])
        with p_top1:
            if max_paso_tray > 0:
                paso_actual = st.slider(
                    f"Paso del agente en la trayectoria (0 a {max_paso_tray})",
                    min_value=0,
                    max_value=max_paso_tray,
                    key="paso_anim",
                )
            else:
                paso_actual = 0
                st.caption("Sin pasos registrados en esta trayectoria.")
        with p_top2:
            velocidad_ms = st.slider("Velocidad (ms/paso)", 40, 800, 160, step=20)

        b1, b2, b3, b4, b5 = st.columns([1.0, 1.0, 1.0, 1.4, 1.0])
        b1.button("⏮ Inicio", use_container_width=True, on_click=cb_ir_paso, args=(0, max_paso_tray))
        b2.button("◀ Paso", use_container_width=True, on_click=cb_mover_paso, args=(-1, max_paso_tray))
        b3.button("Paso ▶", use_container_width=True, on_click=cb_mover_paso, args=(1, max_paso_tray))
        reproducir_tray = b4.button("▶ Animar agente", use_container_width=True)
        b5.button("Final ⏭", use_container_width=True, on_click=cb_ir_paso, args=(max_paso_tray, max_paso_tray))

    taxi_pasajero, taxi_destino = 0, 1
    sincronizar_taxi = True
    if meta["nombre"] == "taxi":
        with st.container(border=True):
            tcol1, tcol2, tcol3 = st.columns([2.0, 2.0, 1.8])
            sincronizar_taxi = tcol3.checkbox(
                "Seguir pasajero/destino del paso",
                value=True,
                help="Actualiza la rebanada 5×5 según el estado real del agente en cada paso.",
            )
            if not sincronizar_taxi or not trayectoria_activa:
                taxi_pasajero = tcol1.selectbox(
                    "Ubicación del pasajero",
                    options=list(range(5)),
                    format_func=lambda i: UBICACIONES_PASAJERO_TAXI[i],
                )
                taxi_destino = tcol2.selectbox(
                    "Destino del viaje",
                    options=list(range(4)),
                    format_func=lambda i: DESTINOS_TAXI[i],
                    index=1,
                )
            else:
                st_actual_taxi = (
                    int(trayectoria_activa[0]["estado"])
                    if paso_actual == 0
                    else int(trayectoria_activa[paso_actual - 1]["siguiente_estado"])
                )
                _, _, taxi_pasajero, taxi_destino = decodificar_estado_taxi(st_actual_taxi)
                tcol1.info(f"Pasajero actual: **{UBICACIONES_PASAJERO_TAXI[taxi_pasajero]}**")
                tcol2.info(f"Destino actual: **{DESTINOS_TAXI[taxi_destino]}**")

    col_mapa, col_info = st.columns([2.9, 1.5])
    placeholder_mapa = col_mapa.empty()
    placeholder_info = col_info.empty()
    placeholder_prog = st.empty()

    def _render_vista_paso(
        snap_obj: Dict[str, Any],
        tray_obj: List[Dict[str, Any]],
        paso_k: int,
        modo_eval_flag: bool,
    ) -> None:
        ep_num = int(snap_obj["episodio"])
        if meta["nombre"] == "taxi":
            pas_vis, dest_vis = taxi_pasajero, taxi_destino
            if sincronizar_taxi and tray_obj:
                st_k = (
                    int(tray_obj[0]["estado"])
                    if paso_k == 0
                    else int(tray_obj[paso_k - 1]["siguiente_estado"])
                )
                _, _, pas_vis, dest_vis = decodificar_estado_taxi(st_k)
            titulo_fig = (
                f"{meta['id_entorno']} · Ep. {ep_num} · Paso {paso_k}/{len(tray_obj)} "
                f"(Pas={pas_vis}, Dest={dest_vis})"
            )
            fig_cur = dibujar_cuadricula_taxi(
                Q_matriz=snap_obj["Q"],
                V_vector=snap_obj["V"],
                politica=snap_obj["politica"],
                meta=meta,
                pasajero=pas_vis,
                destino=dest_vis,
                titulo=titulo_fig,
                mostrar_valores=mostrar_valores,
                mostrar_flechas=mostrar_flechas,
                trayectoria=tray_obj,
                paso_anim=paso_k,
            )
        else:
            etq_eps = "ε = 0,000 (voraz)" if modo_eval_flag else f"ε = {snap_obj['epsilon']:.3f}"
            titulo_fig = (
                f"{meta['id_entorno']} · Ep. {ep_num} · Paso {paso_k}/{len(tray_obj)} ({etq_eps})"
            )
            fig_cur = dibujar_cuadricula_estandar(
                Q_matriz=snap_obj["Q"],
                V_vector=snap_obj["V"],
                politica=snap_obj["politica"],
                meta=meta,
                titulo=titulo_fig,
                modo_mapa=modo_mapa,
                mostrar_valores=mostrar_valores,
                mostrar_flechas=mostrar_flechas,
                trayectoria=tray_obj,
                paso_anim=paso_k,
            )
        placeholder_mapa.pyplot(fig_cur, use_container_width=True)
        plt.close(fig_cur)

        with placeholder_info.container(border=True):
            if snap_obj["exito"]:
                badge_cls, badge_txt = "sim-badge-ok", "Éxito en meta"
            elif snap_obj["terminado"]:
                badge_cls, badge_txt = "sim-badge-err", "Trampa / Hoyo"
            elif snap_obj["truncado"]:
                badge_cls, badge_txt = "sim-badge-warn", "Truncado"
            else:
                badge_cls, badge_txt = "sim-badge-info", "Finalizado"

            st.markdown(
                f"**Episodio {ep_num} (`historial_`)** &nbsp; "
                f"<span class='sim-badge {badge_cls}'>{badge_txt}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="detail-grid">
                    <div class="detail-item"><span class="d-lbl">Recompensa ep.</span><span class="d-val">{snap_obj['recompensa_total']:.2f}</span></div>
                    <div class="detail-item"><span class="d-lbl">Pasos ep.</span><span class="d-val">{snap_obj['pasos']}</span></div>
                    <div class="detail-item"><span class="d-lbl">ε del episodio</span><span class="d-val">{snap_obj['epsilon']:.4f}</span></div>
                    <div class="detail-item"><span class="d-lbl">Trayectoria</span><span class="d-val">{'Voraz (ε=0)' if modo_eval_flag else 'Entren. (ε-voraz)'}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Transición en el paso actual**")
            if paso_k == 0 or not tray_obj:
                st.caption("Paso 0: el agente inicia en el estado de partida antes de ejecutar su primera acción.")
            else:
                tr = tray_obj[paso_k - 1]
                rec_acum = sum(float(p["recompensa"]) for p in tray_obj[:paso_k])
                a_idx = int(tr["accion"])
                a_nom = meta["nombres_acciones"][a_idx]
                a_simb = meta["simbolos_acciones"][a_idx]
                taxi_row_html = ""
                if meta["nombre"] == "taxi":
                    tf, tc, tpas, tdest = decodificar_estado_taxi(int(tr["siguiente_estado"]))
                    taxi_row_html = (
                        f"<div class='detail-item' style='grid-column:span 2;'>"
                        f"<span class='d-lbl'>Taxi decodificado</span>"
                        f"<span class='d-val'>f={tf}, c={tc}, pas={tpas}, dest={tdest}</span></div>"
                    )
                st.markdown(
                    f"""
                    <div class="detail-grid">
                        <div class="detail-item"><span class="d-lbl">Paso</span><span class="d-val">{tr['paso']} / {len(tray_obj)}</span></div>
                        <div class="detail-item"><span class="d-lbl">Transición</span><span class="d-val">s={tr['estado']} → s'={tr['siguiente_estado']}</span></div>
                        <div class="detail-item"><span class="d-lbl">Acción aₜ</span><span class="d-val">{a_idx}: {a_nom} ({a_simb})</span></div>
                        <div class="detail-item"><span class="d-lbl">Recompensa rₜ₊₁</span><span class="d-val">{tr['recompensa']:+.2f}</span></div>
                        <div class="detail-item"><span class="d-lbl">Acumulado</span><span class="d-val">{rec_acum:+.2f}</span></div>
                        <div class="detail-item"><span class="d-lbl">Term / Trunc</span><span class="d-val">{'Sí' if tr['terminado'] else 'No'} / {'Sí' if tr['truncado'] else 'No'}</span></div>
                        {taxi_row_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption(
                "Leyenda: `A`/`T+` = posición del agente; `·` = acciones empatadas en Q; "
                "`*` = empate parcial (desempate por menor índice en `historial_`)."
            )

    if animar_episodios:
        indices_anim = np.linspace(0, len(episodios_disp) - 1, num=min(24, len(episodios_disp)), dtype=int)
        indices_anim = sorted(set(int(i) for i in indices_anim))
        barra_p = placeholder_prog.progress(0, text="Animando evolución de episodios...")
        for idx_anim, i_snap in enumerate(indices_anim, start=1):
            sn_i = agente.historial_[i_snap]
            tray_i = sn_i["trayectoria"]
            _render_vista_paso(sn_i, tray_i, len(tray_i), modo_eval_flag=False)
            barra_p.progress(idx_anim / len(indices_anim), text=f"Episodio {sn_i['episodio']} / {episodios_disp[-1]}")
            time.sleep(velocidad_ms / 1000.0)
        placeholder_prog.empty()
    elif reproducir_tray and max_paso_tray > 0:
        salto = 1 if max_paso_tray <= 45 else max(1, max_paso_tray // 40)
        sec_pasos = list(range(0, max_paso_tray + 1, salto))
        if sec_pasos[-1] != max_paso_tray:
            sec_pasos.append(max_paso_tray)
        barra_p = placeholder_prog.progress(0, text="Animando recorrido del agente...")
        for idx_k, k in enumerate(sec_pasos, start=1):
            _render_vista_paso(snap, trayectoria_activa, k, modo_eval_flag=es_modo_eval)
            barra_p.progress(idx_k / len(sec_pasos), text=f"Paso {k} / {max_paso_tray}")
            time.sleep(velocidad_ms / 1000.0)
        placeholder_prog.empty()
    else:
        _render_vista_paso(snap, trayectoria_activa, paso_actual, modo_eval_flag=es_modo_eval)

    with st.expander("📋 Ver tabla completa de la trayectoria activa"):
        if trayectoria_activa:
            df_tray = pd.DataFrame(trayectoria_activa)
            df_tray["accion_nombre"] = df_tray["accion"].map(
                lambda a: f"{meta['nombres_acciones'][int(a)]} ({meta['simbolos_acciones'][int(a)]})"
            )
            st.dataframe(df_tray, use_container_width=True, hide_index=True)
        else:
            st.info("No hay pasos registrados en esta trayectoria.")

    return ep_seleccionado, snap


def render_tab_curvas(
    agente: AgenteQLearning,
    delta_q_serie: List[Tuple[int, float]],
    ep_seleccionado: int,
    meta: Dict[str, Any],
) -> None:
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
        episodio_actual=ep_seleccionado,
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


def render_tab_comparacion_vi(
    snap: Dict[str, Any],
    vi_ref: Optional[Dict[str, Any]],
    ep_seleccionado: int,
    meta: Dict[str, Any],
) -> None:
    st.subheader("Contraste contra Referencia Teórica: Iteración de Valores (Reto adicional)", anchor=False)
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
    brecha_lbl = "Brecha |V(s₀) − V*(s₀)|" if metricas_vi["brecha_s0"] is not None else "Error ‖V − V*‖∞"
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
            snap["Q"], snap["V"], snap["politica"], meta, p_vi, d_vi,
            titulo=f"Q-Learning (Episodio {ep_seleccionado})",
            discrepancias=discrepancias,
        )
        fig_vi = dibujar_cuadricula_taxi(
            vi_ref["Q"], vi_ref["V"], vi_ref["politica"], meta, p_vi, d_vi,
            titulo="Referencia óptima · Iteración de Valores (V*, π*)",
        )
    else:
        fig_ql = dibujar_cuadricula_estandar(
            snap["Q"], snap["V"], snap["politica"], meta,
            titulo=f"Q-Learning · Ep. {ep_seleccionado} (borde rojo = difiere de π*)",
            discrepancias=discrepancias,
        )
        fig_vi = dibujar_cuadricula_estandar(
            vi_ref["Q"], vi_ref["V"], vi_ref["politica"], meta,
            titulo="Referencia óptima · Iteración de Valores (V*, π*)",
        )

    if meta["nombre"] == "cliff_walking":
        st.pyplot(fig_ql, use_container_width=True)
        st.pyplot(fig_vi, use_container_width=True)
    else:
        col_ql, col_vi = st.columns(2)
        col_ql.pyplot(fig_ql, use_container_width=True)
        col_vi.pyplot(fig_vi, use_container_width=True)
    plt.close(fig_ql)
    plt.close(fig_vi)


def render_tab_inspector_q(
    agente: AgenteQLearning,
    snap: Dict[str, Any],
    ep_seleccionado: int,
    meta: Dict[str, Any],
) -> None:
    st.subheader(
        f"Inspector de la Tabla Q · Episodio {ep_seleccionado} "
        f"({meta['n_estados']} × {meta['n_acciones']} = {agente.contar_parametros()} parámetros)",
        anchor=False,
    )
    ic1, ic2 = st.columns([1.4, 2.4])
    with ic1:
        with st.container(border=True):
            estado_sel = int(
                st.number_input(
                    f"Seleccionar estado s (0 a {meta['n_estados'] - 1})",
                    min_value=0,
                    max_value=meta["n_estados"] - 1,
                    value=int(meta["celdas_especiales"].get("inicio", [0])[0])
                    if meta["celdas_especiales"].get("inicio")
                    else 0,
                    step=1,
                )
            )
            fila_q = snap["Q"][estado_sel]
            mejor_a = int(snap["politica"][estado_sel])
            if meta["nombre"] == "taxi":
                tf, tc, tpas, tdest = decodificar_estado_taxi(estado_sel)
                sub_estado = f"fila={tf}, col={tc}, pas={tpas}, dest={tdest}"
                st.info(f"Decodificación Taxi-v3: **{sub_estado}**")
            else:
                fil, col = divmod(estado_sel, meta["forma_cuadricula"][1])
                sub_estado = f"fila={fil}, col={col}"
                st.info(f"Coordenada en cuadrícula: **({fil}, {col})**")

            st.markdown(
                f"- **V({estado_sel}) = max Q:** `{float(np.max(fila_q)):.4f}`\n"
                f"- **Acción voraz:** `{mejor_a}` "
                f"({meta['nombres_acciones'][mejor_a]} `{meta['simbolos_acciones'][mejor_a]}`)"
            )
            if estado_tiene_empate_maximo(fila_q):
                st.warning("Múltiples acciones empatan en el valor máximo Q para este estado.")

    with ic2:
        fig_barras = dibujar_barras_q_estado(
            fila_q=fila_q,
            nombres_acciones=meta["nombres_acciones"],
            simbolos_acciones=meta["simbolos_acciones"],
            estado=estado_sel,
            subtitulo=sub_estado,
        )
        st.pyplot(fig_barras, use_container_width=True)
        plt.close(fig_barras)

    columnas_q = [
        f"a={i} {nom} ({simb})"
        for i, (nom, simb) in enumerate(zip(meta["nombres_acciones"], meta["simbolos_acciones"]))
    ]
    df_q = pd.DataFrame(snap["Q"], columns=columnas_q)
    df_q.insert(0, "Estado", np.arange(meta["n_estados"]))
    df_q["V(s)"] = snap["V"]
    df_q["Política π(s)"] = [
        f"{int(a)}: {meta['simbolos_acciones'][int(a)]}" for a in snap["politica"]
    ]
    st.dataframe(df_q.round(4), use_container_width=True, height=340, hide_index=True)

    csv_bytes = df_q.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇ Descargar tabla Q (episodio {ep_seleccionado}) en CSV",
        data=csv_bytes,
        file_name=f"tabla_q_{meta['nombre']}_ep{ep_seleccionado}.csv",
        mime="text/csv",
    )


def render_tab_ejemplo_c2() -> None:
    st.subheader("Traza controlada del Ejemplo Resuelto a Mano (C2 y C4 · Cuadrícula 3×3)", anchor=False)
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
                termino_fut = "0 (terminal)" if reg["terminado"] else f"0,9 × {reg['max_q_sig']:.3f}"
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
