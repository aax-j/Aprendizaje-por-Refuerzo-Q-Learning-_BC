# Estilos CSS 100 % offline y componentes visuales reutilizables (encabezado y KPIs).

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import streamlit as st

from src.modelo_propio import AgenteQLearning

CSS_RESPONSIVO_OFFLINE = """
<style>
/* Ocultar herramientas nativas no deseadas de Streamlit (Deploy, Print, Record, Menú 3 puntos, Footer) */
#MainMenu,
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stToolbarActions"],
[data-testid="stDecoration"],
footer {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Eliminar todos los hipervínculos / anclas en títulos, subtítulos y markdown */
a.header-anchor,
[data-testid="stHeaderActionElements"],
h1 a, h2 a, h3 a, h4 a, h5 a, h6 a,
.stMarkdown a[href^="#"] {
    display: none !important;
    pointer-events: none !important;
}

/* Contenedor principal más aprovechado y adaptable hasta tamaños mínimos */
.block-container {
    padding-top: 2.4rem !important;
    padding-bottom: 1.8rem !important;
    padding-left: clamp(0.75rem, 2.2vw, 2.2rem) !important;
    padding-right: clamp(0.75rem, 2.2vw, 2.2rem) !important;
    max-width: 1520px;
    overflow-x: clip;
}

/* Encabezado compacto con tipografía fluida */
.sim-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem 1rem;
    padding: 0.75rem 1rem;
    border-radius: 0.75rem;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
    margin-bottom: 0.75rem;
}
.sim-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}
.sim-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(148, 163, 184, 0.14);
    white-space: nowrap;
}
.sim-badge-ok {
    border-color: rgba(22, 163, 74, 0.45);
    background: rgba(22, 163, 74, 0.16);
}
.sim-badge-warn {
    border-color: rgba(217, 119, 6, 0.50);
    background: rgba(217, 119, 6, 0.16);
}
.sim-badge-err {
    border-color: rgba(220, 38, 38, 0.50);
    background: rgba(220, 38, 38, 0.16);
}
.sim-badge-info {
    border-color: rgba(37, 99, 235, 0.45);
    background: rgba(37, 99, 235, 0.16);
}

/* Rejilla CSS responsiva para tarjetas KPI (se adapta sola de 5 cols -> 3 -> 2 -> 1) */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.6rem;
    margin-bottom: 0.85rem;
}
.kpi-card {
    padding: 0.65rem 0.85rem;
    border-radius: 0.65rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: rgba(148, 163, 184, 0.08);
    min-width: 0;
}
.kpi-label {
    font-size: 0.74rem;
    opacity: 0.80;
    margin-bottom: 0.15rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-value {
    font-size: clamp(1.05rem, 1.7vw, 1.45rem);
    font-weight: 700;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.73rem;
    opacity: 0.78;
    margin-top: 0.18rem;
}

/* Tarjeta compacta de detalle de episodio / transición */
.detail-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.42rem;
    margin: 0.45rem 0 0.55rem 0;
}
.detail-item {
    padding: 0.42rem 0.55rem;
    border-radius: 0.5rem;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.07);
    min-width: 0;
}
.detail-item .d-lbl {
    font-size: 0.70rem;
    opacity: 0.76;
    display: block;
}
.detail-item .d-val {
    font-size: 0.88rem;
    font-weight: 600;
    word-break: break-word;
}

/* Barra de pestañas desplazable horizontalmente en pantallas angostas */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    overflow-x: auto;
    overflow-y: hidden;
    flex-wrap: nowrap;
    scrollbar-width: thin;
    padding-bottom: 0.2rem;
}
.stTabs [data-baseweb="tab"] {
    white-space: nowrap;
    padding: 0.42rem 0.78rem !important;
    font-size: clamp(0.78rem, 1.05vw, 0.90rem) !important;
    border-radius: 0.45rem 0.45rem 0 0;
}

/* Botones compactos sin saltos feos */
.stButton > button {
    padding: 0.36rem 0.55rem !important;
    font-size: 0.84rem !important;
    min-height: 2.2rem !important;
    border-radius: 0.5rem !important;
}

/* Sidebar más compacta */
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.85rem !important;
    padding-left: 0.9rem !important;
    padding-right: 0.9rem !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-size: 0.98rem !important;
    margin-top: 0.55rem !important;
    margin-bottom: 0.3rem !important;
}

/* Envoltura segura de columnas en cualquier ancho (evita recortes con sidebar abierta) */
[data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important;
    gap: 0.5rem !important;
    align-items: stretch;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    min-width: 0 !important;
}

/* Espaciador de alineación para botones junto a slider en escritorio */
.ep-btn-spacer {
    height: 1.45rem;
}

/* Breakpoint portátil con sidebar abierta o pantalla dividida (<= 1320px) */
@media (max-width: 1320px) {
    .ep-btn-spacer {
        display: none;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: min(175px, 100%) !important;
        flex: 1 1 175px !important;
    }
}

/* Breakpoint tablet / ventana angosta (<= 900px) */
@media (max-width: 900px) {
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: min(210px, 100%) !important;
        flex: 1 1 210px !important;
    }
}

/* Breakpoint pantallas pequeñas / ventana mínima (<= 640px) */
@media (max-width: 640px) {
    .block-container {
        padding-top: 3.5rem !important;
        padding-left: 0.55rem !important;
        padding-right: 0.55rem !important;
    }
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .detail-grid {
        grid-template-columns: 1fr;
    }
    .sim-header {
        padding: 0.6rem 0.75rem;
    }
}

/* Protección contra desbordamiento horizontal en pantallas muy angostas (>= 320px) */
@media (max-width: 400px) {
    .kpi-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def aplicar_estilos() -> None:
    # Inyecta la hoja de estilos offline en la página actual de Streamlit.
    st.markdown(CSS_RESPONSIVO_OFFLINE, unsafe_allow_html=True)


def render_barra_utilidades() -> None:
    # Barra superior mínima con únicamente los botones Rerun y Clear cache.
    util_esp, util_rerun, util_cache = st.columns([5.6, 1.15, 1.35])
    with util_esp:
        st.empty()
    if util_rerun.button("🔄 Rerun", use_container_width=True, key="btn_util_rerun"):
        st.rerun()
    if util_cache.button("🧹 Clear cache", use_container_width=True, key="btn_util_clear_cache"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state.pop("simulacion", None)
        st.session_state["paso_anim"] = 0
        st.rerun()


def render_encabezado(meta: Dict[str, Any], cfg_run: Dict[str, Any]) -> None:
    # Renderiza el banner principal con insignia del entorno, dinámica e hiperparámetros activos.
    dinamica_lbl = "Estocástica" if meta["es_estocastico"] else "Determinista"
    dinamica_cls = "sim-badge-warn" if meta["es_estocastico"] else "sim-badge-ok"
    st.markdown(
        f"""
        <div class="sim-header">
            <div style="font-size:clamp(1.18rem, 2.1vw, 1.75rem);font-weight:700;line-height:1.2;">🧭 Simulador Interactivo de Q-Learning Tabular</div>
            <div class="sim-badges">
                <span class="sim-badge sim-badge-info">{meta['id_entorno']}</span>
                <span class="sim-badge {dinamica_cls}">{dinamica_lbl}</span>
                <span class="sim-badge">α={cfg_run['alpha']:.2f} · γ={cfg_run['gamma']:.2f} · ε₀={cfg_run['epsilon']:.2f}</span>
                <span class="sim-badge">Semilla {cfg_run['random_state']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis_responsivos(
    agente: AgenteQLearning,
    eval_res: Dict[str, Any],
    sim: Dict[str, Any],
) -> None:
    # Tarjetas KPI con CSS Grid auto-fit (se adaptan automáticamente a cualquier ancho de pantalla).
    ult_n = min(100, len(agente.recompensas_por_episodio_))
    rec_entren_ult = float(np.mean(agente.recompensas_por_episodio_[-ult_n:]))
    n_params = f"{agente.contar_parametros():,}".replace(",", " ")
    n_caps = len(sim["episodios_disponibles"])

    html = f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Parámetros |S| × |A|</div>
            <div class="kpi-value">{n_params}</div>
            <div class="kpi-sub">{agente.n_estados_} estados × {agente.n_acciones_} acciones</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Entren. (últ. {ult_n} ep.)</div>
            <div class="kpi-value">{rec_entren_ult:.2f}</div>
            <div class="kpi-sub">Política ε-voraz</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Evaluación voraz (ε=0)</div>
            <div class="kpi-value">{eval_res['recompensa_media']:.2f}</div>
            <div class="kpi-sub">DE: {eval_res['recompensa_std']:.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Éxito eval. / Pasos</div>
            <div class="kpi-value">{100.0 * eval_res['tasa_exito']:.1f} %</div>
            <div class="kpi-sub">{eval_res['pasos_medios']:.1f} pasos medios</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Tiempo ejecución</div>
            <div class="kpi-value">{sim['tiempo_entrenamiento_s']:.2f} s</div>
            <div class="kpi-sub">{n_caps} capturas en historial_</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
