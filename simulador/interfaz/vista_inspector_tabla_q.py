# Pestaña 4 del simulador: Inspector de Tabla Q por estado y descarga en CSV.

from __future__ import annotations

from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from simulador.graficos.barras_valores_q import dibujar_barras_q_estado
from simulador.logica.metricas_comparacion_vi_c4 import estado_tiene_empate_maximo
from simulador.logica.proyeccion_entorno_taxi import decodificar_estado_taxi
from src.modelo_propio import AgenteQLearning


def renderizar_vista_inspector_q(
    agente: AgenteQLearning,
    snap: Dict[str, Any],
    ep_seleccionado: int,
    meta: Dict[str, Any],
) -> None:
    """Renderiza el inspector de Q(s, a) por estado, la tabla completa y el CSV."""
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
                st.warning(
                    "Múltiples acciones empatan en el valor máximo Q para este estado."
                )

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
        for i, (nom, simb) in enumerate(
            zip(meta["nombres_acciones"], meta["simbolos_acciones"])
        )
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
