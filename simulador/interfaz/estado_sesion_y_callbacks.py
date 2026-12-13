# Gestión de st.session_state, callbacks reactivos y recolección de configuración.

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from datos.entornos import CONFIG_EJEMPLO_3X3
from simulador.logica.ejecucion_modelo_propio_c3 import recomendar_frecuencia_historial
from simulador.logica.presets_experimentos_c5 import (
    DEFAULTS_POR_ENTORNO,
    PRESETS_ESCENARIOS,
)


def inicializar_widget_defaults() -> None:
    """Inicializa los valores por defecto en st.session_state la primera vez."""
    if "ui_inicializado" not in st.session_state:
        base = DEFAULTS_POR_ENTORNO["cuadricula_3x3"]
        st.session_state["ui_preset"] = "C2 · Cuadrícula 3×3 (convergencia base)"
        st.session_state["ui_entorno"] = "cuadricula_3x3"
        st.session_state["ui_entorno_prev"] = "cuadricula_3x3"
        st.session_state["ui_is_slippery"] = base["is_slippery"]
        st.session_state["ui_map_name"] = base["map_name"]
        st.session_state["ui_alpha"] = base["alpha"]
        st.session_state["ui_gamma"] = base["gamma"]
        st.session_state["ui_epsilon"] = base["epsilon"]
        st.session_state["ui_epsilon_min"] = base["epsilon_min"]
        st.session_state["ui_epsilon_decay"] = base["epsilon_decay"]
        st.session_state["ui_tipo_decaimiento"] = base["tipo_decaimiento"]
        st.session_state["ui_desempate"] = base["desempate"]
        st.session_state["ui_episodios"] = base["episodios"]
        st.session_state["ui_max_pasos"] = base["max_pasos_episodio"]
        st.session_state["ui_episodios_eval"] = base["episodios_eval"]
        st.session_state["ui_seed"] = base["random_state"]
        st.session_state["ui_valor_q0"] = base["valor_inicial_q"]
        st.session_state["ui_hist_cada_auto"] = True
        st.session_state["ui_hist_cada_manual"] = 1
        st.session_state["ui_calcular_vi"] = True
        st.session_state["ui_es_estoc_3x3"] = False
        st.session_state["ui_prob_exito_3x3"] = 0.80
        st.session_state["ui_r_paso_3x3"] = float(
            CONFIG_EJEMPLO_3X3["recompensa_paso"]
        )
        st.session_state["ui_r_meta_3x3"] = float(
            CONFIG_EJEMPLO_3X3["recompensa_meta"]
        )
        st.session_state["ui_r_trampa_3x3"] = float(
            CONFIG_EJEMPLO_3X3["recompensa_trampa"]
        )
        st.session_state["ui_obs_3x3"] = []
        st.session_state["ui_inicializado"] = True


def asegurar_claves_condicionales() -> None:
    """Garantiza que las claves de widgets condicionales existan antes de renderizar."""
    ent = st.session_state.get("ui_entorno", "cuadricula_3x3")
    base = DEFAULTS_POR_ENTORNO.get(ent, DEFAULTS_POR_ENTORNO["cuadricula_3x3"])
    st.session_state.setdefault("ui_is_slippery", base["is_slippery"])
    st.session_state.setdefault("ui_map_name", base["map_name"])
    st.session_state.setdefault("ui_epsilon_min", base["epsilon_min"])
    st.session_state.setdefault("ui_epsilon_decay", base["epsilon_decay"])
    st.session_state.setdefault("ui_hist_cada_manual", 1)
    st.session_state.setdefault("ui_es_estoc_3x3", False)
    st.session_state.setdefault("ui_prob_exito_3x3", 0.80)
    st.session_state.setdefault(
        "ui_r_paso_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_paso"])
    )
    st.session_state.setdefault(
        "ui_r_meta_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_meta"])
    )
    st.session_state.setdefault(
        "ui_r_trampa_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_trampa"])
    )
    st.session_state.setdefault("ui_obs_3x3", [])


def aplicar_valores_ui(valores: Dict[str, Any]) -> None:
    """Sincroniza un diccionario de hiperparámetros con las claves de la barra lateral."""
    mapa = {
        "entorno": "ui_entorno",
        "is_slippery": "ui_is_slippery",
        "map_name": "ui_map_name",
        "alpha": "ui_alpha",
        "gamma": "ui_gamma",
        "epsilon": "ui_epsilon",
        "epsilon_min": "ui_epsilon_min",
        "epsilon_decay": "ui_epsilon_decay",
        "tipo_decaimiento": "ui_tipo_decaimiento",
        "desempate": "ui_desempate",
        "episodios": "ui_episodios",
        "max_pasos_episodio": "ui_max_pasos",
        "episodios_eval": "ui_episodios_eval",
        "random_state": "ui_seed",
        "valor_inicial_q": "ui_valor_q0",
    }
    for k_src, k_dst in mapa.items():
        if k_src in valores:
            st.session_state[k_dst] = valores[k_src]


def on_preset_change() -> None:
    preset_nombre = st.session_state["ui_preset"]
    datos = PRESETS_ESCENARIOS.get(preset_nombre)
    if datos is not None:
        aplicar_valores_ui(datos)
        st.session_state["ui_entorno_prev"] = st.session_state["ui_entorno"]


def on_entorno_change() -> None:
    nuevo_env = st.session_state["ui_entorno"]
    if nuevo_env != st.session_state.get("ui_entorno_prev"):
        aplicar_valores_ui(DEFAULTS_POR_ENTORNO[nuevo_env])
        st.session_state["ui_preset"] = "Personalizado"
        st.session_state["ui_entorno_prev"] = nuevo_env


def restablecer_defaults_entorno() -> None:
    ent = st.session_state.get("ui_entorno", "cuadricula_3x3")
    aplicar_valores_ui(DEFAULTS_POR_ENTORNO[ent])
    st.session_state["ui_es_estoc_3x3"] = False
    st.session_state["ui_prob_exito_3x3"] = 0.80
    st.session_state["ui_r_paso_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_paso"])
    st.session_state["ui_r_meta_3x3"] = float(CONFIG_EJEMPLO_3X3["recompensa_meta"])
    st.session_state["ui_r_trampa_3x3"] = float(
        CONFIG_EJEMPLO_3X3["recompensa_trampa"]
    )
    st.session_state["ui_obs_3x3"] = []
    st.session_state["ui_preset"] = "Personalizado"


# Callbacks de navegación instantánea (sin desfase de 1 clic en Streamlit)
def cb_cambiar_ep(episodios_disp: List[int], delta: int) -> None:
    actual = st.session_state.get("ep_sel", episodios_disp[-1])
    if actual not in episodios_disp:
        st.session_state["ep_sel"] = episodios_disp[-1]
        st.session_state["paso_anim"] = 0
        return
    pos = episodios_disp.index(actual)
    nueva_pos = max(0, min(len(episodios_disp) - 1, pos + delta))
    st.session_state["ep_sel"] = episodios_disp[nueva_pos]
    st.session_state["paso_anim"] = 0


def cb_ir_paso(nuevo_paso: int, max_paso: int) -> None:
    st.session_state["paso_anim"] = max(0, min(max_paso, int(nuevo_paso)))


def cb_mover_paso(delta: int, max_paso: int) -> None:
    actual = int(st.session_state.get("paso_anim", 0))
    st.session_state["paso_anim"] = max(0, min(max_paso, actual + delta))


def cb_cambio_modo_tray() -> None:
    st.session_state["paso_anim"] = 0


def recolectar_config_actual() -> Dict[str, Any]:
    """Construye el diccionario de configuración activo desde los controles UI."""
    episodios = int(st.session_state.get("ui_episodios", 200))
    hist_cada = (
        recomendar_frecuencia_historial(episodios)
        if st.session_state.get("ui_hist_cada_auto", True)
        else int(st.session_state.get("ui_hist_cada_manual", 1))
    )
    return {
        "entorno": st.session_state.get("ui_entorno", "cuadricula_3x3"),
        "is_slippery": bool(st.session_state.get("ui_is_slippery", False)),
        "map_name": str(st.session_state.get("ui_map_name", "4x4")),
        "alpha": float(st.session_state.get("ui_alpha", 0.50)),
        "gamma": float(st.session_state.get("ui_gamma", 0.90)),
        "epsilon": float(st.session_state.get("ui_epsilon", 0.20)),
        "epsilon_min": float(st.session_state.get("ui_epsilon_min", 0.01)),
        "epsilon_decay": float(st.session_state.get("ui_epsilon_decay", 0.9800)),
        "tipo_decaimiento": str(
            st.session_state.get("ui_tipo_decaimiento", "exponencial")
        ),
        "desempate": str(st.session_state.get("ui_desempate", "primero")),
        "episodios": episodios,
        "max_pasos_episodio": int(st.session_state.get("ui_max_pasos", 50)),
        "episodios_eval": int(st.session_state.get("ui_episodios_eval", 5)),
        "random_state": int(st.session_state.get("ui_seed", 42)),
        "valor_inicial_q": float(st.session_state.get("ui_valor_q0", 0.0)),
        "guardar_historial_cada": max(1, hist_cada),
        "calcular_vi": bool(st.session_state.get("ui_calcular_vi", True)),
        "es_estocastico_3x3": bool(st.session_state.get("ui_es_estoc_3x3", False)),
        "prob_exito_3x3": float(st.session_state.get("ui_prob_exito_3x3", 0.80)),
        "recompensa_paso": float(
            st.session_state.get(
                "ui_r_paso_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_paso"])
            )
        ),
        "recompensa_meta": float(
            st.session_state.get(
                "ui_r_meta_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_meta"])
            )
        ),
        "recompensa_trampa": float(
            st.session_state.get(
                "ui_r_trampa_3x3", float(CONFIG_EJEMPLO_3X3["recompensa_trampa"])
            )
        ),
        "obstaculos_3x3": tuple(sorted(st.session_state.get("ui_obs_3x3", []))),
    }
