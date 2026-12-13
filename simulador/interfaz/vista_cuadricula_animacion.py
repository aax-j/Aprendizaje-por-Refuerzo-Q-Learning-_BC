# Pestaña 1 del simulador: Cuadrícula (mapa de calor V/Q, flechas) y animación paso a paso.

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from simulador.graficos.mapa_cuadricula_q_v import dibujar_cuadricula_estandar
from simulador.graficos.mapa_taxi_5x5 import dibujar_cuadricula_taxi
from simulador.interfaz.estado_sesion_y_callbacks import (
    cb_cambiar_ep,
    cb_cambio_modo_tray,
    cb_ir_paso,
    cb_mover_paso,
)
from simulador.logica.presets_experimentos_c5 import (
    DESTINOS_TAXI,
    UBICACIONES_PASAJERO_TAXI,
)
from simulador.logica.proyeccion_entorno_taxi import decodificar_estado_taxi
from src.modelo_propio import AgenteQLearning


def renderizar_vista_cuadricula(
    agente: AgenteQLearning,
    meta: Dict[str, Any],
    eval_res: Dict[str, Any],
    episodios_disp: List[int],
) -> Tuple[int, Dict[str, Any]]:
    """Renderiza la pestaña principal de cuadrícula y retorna (ep_seleccionado, snap)."""
    if st.session_state.get("ep_sel") not in episodios_disp:
        st.session_state["ep_sel"] = episodios_disp[-1]

    # Contenedor superior de navegación de episodios y opciones de mapa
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

    # Contenedor de animación paso a paso del agente (callbacks instantáneos sin lag)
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
        b1.button(
            "⏮ Inicio",
            use_container_width=True,
            on_click=cb_ir_paso,
            args=(0, max_paso_tray),
        )
        b2.button(
            "◀ Paso",
            use_container_width=True,
            on_click=cb_mover_paso,
            args=(-1, max_paso_tray),
        )
        b3.button(
            "Paso ▶",
            use_container_width=True,
            on_click=cb_mover_paso,
            args=(1, max_paso_tray),
        )
        reproducir_tray = b4.button("▶ Animar agente", use_container_width=True)
        b5.button(
            "Final ⏭",
            use_container_width=True,
            on_click=cb_ir_paso,
            args=(max_paso_tray, max_paso_tray),
        )

    # Para Taxi-v3: controles de proyección 5×5 siempre sincronizados con paso_actual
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
                _, _, taxi_pasajero, taxi_destino = decodificar_estado_taxi(
                    st_actual_taxi
                )
                tcol1.info(
                    f"Pasajero actual: **{UBICACIONES_PASAJERO_TAXI[taxi_pasajero]}**"
                )
                tcol2.info(f"Destino actual: **{DESTINOS_TAXI[taxi_destino]}**")

    # Área visual principal (en pantallas <= 1024px se apila limpiamente por CSS)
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
            etq_eps = (
                "ε = 0,000 (voraz)"
                if modo_eval_flag
                else f"ε = {snap_obj['epsilon']:.3f}"
            )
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
                st.caption(
                    "Paso 0: el agente inicia en el estado de partida antes de ejecutar su primera acción."
                )
            else:
                tr = tray_obj[paso_k - 1]
                rec_acum = sum(float(p["recompensa"]) for p in tray_obj[:paso_k])
                a_idx = int(tr["accion"])
                a_nom = meta["nombres_acciones"][a_idx]
                a_simb = meta["simbolos_acciones"][a_idx]
                taxi_row_html = ""
                if meta["nombre"] == "taxi":
                    tf, tc, tpas, tdest = decodificar_estado_taxi(
                        int(tr["siguiente_estado"])
                    )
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
        indices_anim = np.linspace(
            0, len(episodios_disp) - 1, num=min(24, len(episodios_disp)), dtype=int
        )
        indices_anim = sorted(set(int(i) for i in indices_anim))
        barra_p = placeholder_prog.progress(0, text="Animando evolución de episodios...")
        for idx_anim, i_snap in enumerate(indices_anim, start=1):
            sn_i = agente.historial_[i_snap]
            tray_i = sn_i["trayectoria"]
            _render_vista_paso(sn_i, tray_i, len(tray_i), modo_eval_flag=False)
            barra_p.progress(
                idx_anim / len(indices_anim),
                text=f"Episodio {sn_i['episodio']} / {episodios_disp[-1]}",
            )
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
        _render_vista_paso(
            snap, trayectoria_activa, paso_actual, modo_eval_flag=es_modo_eval
        )

    with st.expander("📋 Ver tabla completa de la trayectoria activa"):
        if trayectoria_activa:
            df_tray = pd.DataFrame(trayectoria_activa)
            df_tray["accion_nombre"] = df_tray["accion"].map(
                lambda a: f"{meta['nombres_acciones'][int(a)]} ({meta['simbolos_acciones'][int(a)]})"
            )
            st.dataframe(df_tray, use_container_width=True, hide_index=True)
        else:
            st.info("No hay pasos registrados en esta trayectoria.")

    return int(ep_seleccionado), snap
