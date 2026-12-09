# Pruebas unitarias y de integración (C4) para AgenteQLearning,
# iteracion_de_valores y cumplimiento estricto de RESTRICCIONES.md.

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import numpy as np
import pytest

from datos.entornos import (
    Cuadricula3x3,
    crear_entorno,
    obtener_metadatos_entorno,
    verificar_entornos_offline,
)
from src.modelo_propio import AgenteQLearning, iteracion_de_valores

RUTA_MODELO_PROPIO = (
    Path(__file__).resolve().parent.parent / "src" / "modelo_propio.py"
)


class _EntornoDiscretoSimple:
    """Stub determinista mínimo de 2 estados para validar truncamiento vs. terminación."""

    def __init__(self, *, terminado: bool, truncado: bool) -> None:
        self.observation_space = type("Space", (), {"n": 2})()
        self.action_space = type("Space", (), {"n": 1})()
        self._terminado = terminado
        self._truncado = truncado

    def reset(self, *, seed: int | None = None) -> Tuple[int, Dict[str, Any]]:
        del seed
        return 0, {}

    def step(self, accion: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        del accion
        return 1, 0.0, self._terminado, self._truncado, {}


# ---------------------------------------------------------------------------
# 1. Auditoría de restricciones (RESTRICCIONES.md)
# ---------------------------------------------------------------------------


def test_auditoria_imports_modelo_propio() -> None:
    """Verifica por AST que src/modelo_propio.py solo importe stdlib y numpy."""
    codigo = RUTA_MODELO_PROPIO.read_text(encoding="utf-8")
    arbol = ast.parse(codigo)

    modulos_importados: Set[str] = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for alias in nodo.names:
                modulos_importados.add(alias.name.split(".")[0])
        elif isinstance(nodo, ast.ImportFrom) and nodo.module:
            modulos_importados.add(nodo.module.split(".")[0])

    permitidos = {"__future__", "math", "typing", "numpy"}
    prohibidos = {
        "gymnasium",
        "gym",
        "sklearn",
        "stable_baselines3",
        "torch",
        "tensorflow",
        "keras",
        "gensim",
        "ray",
    }
    assert modulos_importados <= permitidos
    assert modulos_importados.isdisjoint(prohibidos)


# ---------------------------------------------------------------------------
# 2. Interfaz común y validaciones del constructor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "excepcion"),
    [
        ({"alpha": 0.0}, ValueError),
        ({"alpha": 1.5}, ValueError),
        ({"alpha": True}, TypeError),
        ({"gamma": -0.1}, ValueError),
        ({"gamma": 1.1}, ValueError),
        ({"gamma": float("nan")}, ValueError),
        ({"epsilon": -0.1}, ValueError),
        ({"epsilon": 1.2}, ValueError),
        ({"epsilon_min": -0.1}, ValueError),
        ({"epsilon_min": 1.1}, ValueError),
        ({"epsilon_decay": 0.0}, ValueError),
        ({"epsilon_decay": 1.1}, ValueError),
        ({"tipo_decaimiento": "cuadratico"}, ValueError),
        ({"desempate": "ultimo"}, ValueError),
        ({"max_pasos_episodio": 0}, ValueError),
        ({"max_pasos_episodio": True}, TypeError),
        ({"guardar_historial_cada": -1}, ValueError),
        ({"guardar_historial_cada": True}, TypeError),
        ({"guardar_trayectoria": 1}, TypeError),
        ({"random_state": True}, TypeError),
    ],
)
def test_validacion_hiperparametros_invalidos(
    kwargs: Dict[str, Any], excepcion: type[Exception]
) -> None:
    """Rechaza hiperparámetros fuera de rango o con tipo inválido."""
    with pytest.raises(excepcion):
        AgenteQLearning(**kwargs)


def test_metodos_requieren_inicializacion() -> None:
    """Lanza RuntimeError si se consultan métodos antes de inicializar/entrenar."""
    agente = AgenteQLearning(random_state=0)
    env = Cuadricula3x3()
    try:
        with pytest.raises(RuntimeError):
            agente.politica()
        with pytest.raises(RuntimeError):
            agente.valores_estado()
        with pytest.raises(RuntimeError):
            agente.contar_parametros()
        with pytest.raises(RuntimeError):
            agente.seleccionar_accion(0)
        with pytest.raises(RuntimeError):
            agente.actualizar_q(0, 0, 0.0, 0, False)
        with pytest.raises(RuntimeError):
            agente.evaluar(env)
    finally:
        env.close()


def test_atributos_aprendidos_y_dimensiones_tabla_q() -> None:
    """Valida sufijos '_' aprendidos, dimensiones (|S|, |A|) y tipos tras entrenar."""
    env = Cuadricula3x3()
    try:
        agente = AgenteQLearning(random_state=42)
        retorno = agente.entrenar(env, episodios=5)
        assert retorno is agente

        atributos_esperados = (
            "Q_",
            "n_estados_",
            "n_acciones_",
            "num_parametros_",
            "episodios_entrenados_",
            "recompensas_por_episodio_",
            "pasos_por_episodio_",
            "epsilons_por_episodio_",
            "historial_",
            "epsilon_actual_",
            "rng_",
        )
        for attr in atributos_esperados:
            assert hasattr(agente, attr)

        assert agente.n_estados_ == 9
        assert agente.n_acciones_ == 4
        assert agente.num_parametros_ == 36
        assert agente.contar_parametros() == 36
        assert agente.Q_.shape == (9, 4)
        assert agente.Q_.dtype == np.float64
        assert agente.episodios_entrenados_ == 5
        assert len(agente.recompensas_por_episodio_) == 5
        assert len(agente.pasos_por_episodio_) == 5
        assert len(agente.epsilons_por_episodio_) == 5
        assert len(agente.historial_) == 5
        assert agente.politica().shape == (9,)
        assert np.issubdtype(agente.politica().dtype, np.integer)
        assert agente.valores_estado().shape == (9,)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Propiedades matemáticas: TD, truncamiento, epsilon-voraz y decaimiento
# ---------------------------------------------------------------------------


def test_actualizacion_td_no_terminal_vs_terminal() -> None:
    """Verifica la ecuación TD con bootstrapping no terminal y anulación terminal."""
    agente = AgenteQLearning(alpha=0.25, gamma=0.8, epsilon=0.0, random_state=0)
    agente.inicializar_tabla_q(n_estados=2, n_acciones=4)
    agente.Q_[1] = np.array([0.0, 4.0, 2.0, -1.0], dtype=np.float64)

    # Transición no terminal: y = 1.0 + 0.8 * max(Q[1]) = 1.0 + 3.2 = 4.2
    err_no_term = agente.actualizar_q(
        estado=0, accion=2, recompensa=1.0, siguiente_estado=1, terminado=False
    )
    assert err_no_term == pytest.approx(4.2)
    assert agente.Q_[0, 2] == pytest.approx(1.05)

    # Transición terminal: y = 5.0 (ignora Q[1])
    err_term = agente.actualizar_q(
        estado=0, accion=3, recompensa=5.0, siguiente_estado=1, terminado=True
    )
    assert err_term == pytest.approx(5.0)
    assert agente.Q_[0, 3] == pytest.approx(1.25)


def test_truncado_conserva_bootstrapping_y_registra_flag() -> None:
    """Distingue truncado de terminado en la actualización TD y en historial_."""
    stub = _EntornoDiscretoSimple(terminado=False, truncado=True)
    agente = AgenteQLearning(alpha=0.5, gamma=0.9, epsilon=0.0, random_state=0)
    agente.inicializar_tabla_q(n_estados=2, n_acciones=1)
    agente.Q_[1, 0] = 10.0

    agente.entrenar(stub, episodios=1, reiniciar=False)
    assert agente.Q_[0, 0] == pytest.approx(4.5)
    assert agente.historial_[0]["truncado"] is True
    assert agente.historial_[0]["terminado"] is False
    assert agente.historial_[0]["exito"] is False
    assert agente.historial_[0]["trayectoria"][-1]["truncado"] is True

    # Límite interno max_pasos_episodio en CliffWalking-v0 (sin truncamiento propio).
    cw = crear_entorno("cliff_walking")
    try:
        ag_cw = AgenteQLearning(epsilon=0.0, max_pasos_episodio=5, random_state=42)
        ag_cw.entrenar(cw, episodios=1)
        snap = ag_cw.historial_[0]
        assert snap["pasos"] == 5
        assert snap["terminado"] is False
        assert snap["truncado"] is True
        assert snap["exito"] is False
        assert snap["trayectoria"][-1]["truncado"] is True
    finally:
        cw.close()


def test_explotacion_determinista_con_epsilon_cero_y_desempate() -> None:
    """Valida selección determinista con epsilon=0 y ambas reglas de desempate."""
    ag_primero = AgenteQLearning(epsilon=0.0, desempate="primero", random_state=7)
    ag_primero.inicializar_tabla_q(2, 4)
    ag_primero.Q_[0] = np.array([1.0, 5.0, 5.0, 2.0])
    elecciones_primero = [ag_primero.seleccionar_accion(0) for _ in range(50)]
    assert all(a == 1 for a in elecciones_primero)

    ag_aleat = AgenteQLearning(epsilon=0.0, desempate="aleatorio", random_state=7)
    ag_aleat.inicializar_tabla_q(2, 4)
    ag_aleat.Q_[0] = np.array([1.0, 5.0, 5.0, 2.0])
    elecciones_aleat = {ag_aleat.seleccionar_accion(0) for _ in range(50)}
    assert elecciones_aleat == {1, 2}


def test_decaimiento_epsilon_ninguno_exponencial_y_lineal() -> None:
    """Comprueba los tres esquemas de decaimiento de epsilon y su piso mínimo."""
    env = Cuadricula3x3()
    try:
        ag_ninguno = AgenteQLearning(
            epsilon=0.4, epsilon_decay=0.5, tipo_decaimiento="ninguno", random_state=0
        )
        ag_ninguno.entrenar(env, episodios=10)
        assert ag_ninguno.epsilon_actual_ == pytest.approx(0.4)

        ag_exp = AgenteQLearning(
            epsilon=1.0,
            epsilon_min=0.1,
            epsilon_decay=0.5,
            tipo_decaimiento="exponencial",
            random_state=0,
        )
        ag_exp.entrenar(env, episodios=3)
        assert ag_exp.epsilon_actual_ == pytest.approx(0.125)
        ag_exp.entrenar(env, episodios=2, reiniciar=False)
        assert ag_exp.epsilon_actual_ == pytest.approx(0.1)

        # Con epsilon_0=0.0, el piso nunca debe elevar epsilon por encima de 0.0.
        ag_cero = AgenteQLearning(
            epsilon=0.0,
            epsilon_min=0.05,
            epsilon_decay=0.9,
            tipo_decaimiento="exponencial",
            random_state=0,
        )
        ag_cero.entrenar(env, episodios=5)
        assert ag_cero.epsilon_actual_ == pytest.approx(0.0)

        # Decaimiento lineal debe funcionar incluso con epsilon_decay=1.0 por defecto.
        ag_lin = AgenteQLearning(
            epsilon=1.0,
            epsilon_min=0.1,
            tipo_decaimiento="lineal",
            random_state=0,
        )
        ag_lin.entrenar(env, episodios=10)
        assert ag_lin.epsilon_actual_ == pytest.approx(0.1, abs=1e-12)
        eps_hist = ag_lin.epsilons_por_episodio_
        assert all(eps_hist[i] > eps_hist[i + 1] for i in range(len(eps_hist) - 1))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 4. Reproducibilidad y contrato de historial_ para el simulador (C6)
# ---------------------------------------------------------------------------


def test_reproducibilidad_con_random_state_y_evaluar_no_muta_q() -> None:
    """Dos corridas con igual random_state en entorno estocástico son idénticas."""
    env1 = crear_entorno("frozen_lake_estocastico")
    env2 = crear_entorno("frozen_lake_estocastico")
    try:
        kwargs = dict(
            alpha=0.2,
            gamma=0.99,
            epsilon=0.8,
            epsilon_min=0.05,
            epsilon_decay=0.95,
            desempate="aleatorio",
            random_state=123,
        )
        ag1 = AgenteQLearning(**kwargs).entrenar(env1, episodios=50)
        ag2 = AgenteQLearning(**kwargs).entrenar(env2, episodios=50)

        assert np.array_equal(ag1.Q_, ag2.Q_)
        assert np.array_equal(ag1.politica(), ag2.politica())
        assert ag1.recompensas_por_episodio_ == ag2.recompensas_por_episodio_
        assert ag1.pasos_por_episodio_ == ag2.pasos_por_episodio_

        q_antes = ag1.Q_.copy()
        ag1.evaluar(env1, episodios=10, seed=123)
        assert np.array_equal(ag1.Q_, q_antes)
    finally:
        env1.close()
        env2.close()


def test_contrato_historial_y_exito_vs_terminado() -> None:
    """Valida estructura de historial_, copia independiente de Q y éxito vs. trampa."""
    env = Cuadricula3x3()
    try:
        agente = AgenteQLearning(
            alpha=0.5, gamma=0.9, epsilon=1.0, desempate="aleatorio", random_state=4
        )
        agente.entrenar(env, episodios=15)

        claves_esperadas = {
            "episodio",
            "Q",
            "V",
            "politica",
            "recompensa_total",
            "pasos",
            "epsilon",
            "terminado",
            "truncado",
            "exito",
            "trayectoria",
        }
        for snap in agente.historial_:
            assert set(snap.keys()) == claves_esperadas
            assert snap["Q"].shape == (9, 4)
            assert snap["V"].shape == (9,)
            assert snap["politica"].shape == (9,)
            assert len(snap["trayectoria"]) == snap["pasos"]

        copia_snap0 = agente.historial_[0]["Q"].copy()
        assert not np.shares_memory(agente.historial_[0]["Q"], agente.Q_)
        agente.Q_[0, 0] = 999.0
        assert np.array_equal(agente.historial_[0]["Q"], copia_snap0)

        # Caer en trampa (s=4) en Cuadricula3x3: terminado=True pero exito=False.
        assert agente._es_episodio_exitoso(env, estado_final=4, terminado=True) is False
        assert agente._es_episodio_exitoso(env, estado_final=8, terminado=True) is True
        assert agente._es_episodio_exitoso(env, estado_final=8, terminado=False) is False

        # Verificar que en FrozenLake-v1 un hoyo (estado 5) no se marca como éxito.
        fl = crear_entorno("frozen_lake_determinista")
        try:
            assert ag_es_exito_hoyo(agente, fl) is False
        finally:
            fl.close()
    finally:
        env.close()


def ag_es_exito_hoyo(agente: AgenteQLearning, fl_env: Any) -> bool:
    return agente._es_episodio_exitoso(fl_env, estado_final=5, terminado=True)


# ---------------------------------------------------------------------------
# 5. Conteo exacto de parámetros y verificación de entornos offline
# ---------------------------------------------------------------------------


def test_conteo_parametros_y_entornos_offline() -> None:
    """Verifica los 5 entornos offline y el conteo exacto |S| x |A|."""
    reporte = verificar_entornos_offline()
    esperados = {
        "cuadricula_3x3": ("Cuadricula3x3-local", 9, 4, 36, False),
        "frozen_lake_determinista": ("FrozenLake-v1", 16, 4, 64, False),
        "frozen_lake_estocastico": ("FrozenLake-v1", 16, 4, 64, True),
        "cliff_walking": ("CliffWalking-v0", 48, 4, 192, False),
        "taxi": ("Taxi-v3", 500, 6, 3000, False),
    }
    assert set(reporte.keys()) == set(esperados.keys())

    for clave, (id_esp, ns, na, n_params, es_est) in esperados.items():
        info = reporte[clave]
        assert info["id_entorno"] == id_esp
        assert info["n_estados"] == ns
        assert info["n_acciones"] == na
        assert info["num_parametros"] == n_params
        assert info["tiene_modelo_P"] is True
        assert info["es_estocastico"] is es_est
        assert info["step_ok"] is True

        env = crear_entorno(clave)
        try:
            meta = obtener_metadatos_entorno(env)
            ag = AgenteQLearning(max_pasos_episodio=20, random_state=0).entrenar(
                env, episodios=1
            )
            assert ag.contar_parametros() == meta["num_parametros"] == n_params
            assert ag.Q_.shape == (ns, na)
        finally:
            env.close()

    meta_cw = obtener_metadatos_entorno("cliff_walking")
    meta_fl = obtener_metadatos_entorno("frozen_lake_determinista")
    assert meta_cw["nombres_acciones"][0] == "Arriba"
    assert meta_fl["nombres_acciones"][0] == "Izquierda"


# ---------------------------------------------------------------------------
# 6. Iteración de Valores y convergencia en los 4 entornos (Opción 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "clave_entorno",
    [
        "cuadricula_3x3",
        "cliff_walking",
        "frozen_lake_determinista",
        "frozen_lake_estocastico",
        "taxi",
    ],
)
def test_iteracion_de_valores_punto_fijo_bellman_en_todos_entornos(
    clave_entorno: str,
) -> None:
    """Comprueba convergencia y residuo de Bellman de iteracion_de_valores."""
    env = crear_entorno(clave_entorno)
    try:
        gamma = 0.99
        res = iteracion_de_valores(env, gamma=gamma, theta=1e-9)
        assert res["convergio"] is True
        assert res["delta_final"] < 1e-9

        base = getattr(env, "unwrapped", env)
        n_s = int(base.observation_space.n)
        n_a = int(base.action_space.n)
        V = res["V"]
        P = base.P

        # Verificar ecuación de optimalidad de Bellman sobre V* obtenido.
        tv = np.zeros(n_s, dtype=np.float64)
        for s in range(n_s):
            q_s = []
            for a in range(n_a):
                acum = 0.0
                for prob, s_sig, rec, term in P[s][a]:
                    fut = 0.0 if term else gamma * float(V[int(s_sig)])
                    acum += float(prob) * (float(rec) + fut)
                q_s.append(acum)
            tv[s] = max(q_s)

        assert np.max(np.abs(V - tv)) < 1e-7

        if clave_entorno == "cuadricula_3x3":
            res_dict = iteracion_de_valores(
                P, gamma=gamma, theta=1e-9, n_estados=n_s, n_acciones=n_a
            )
            assert np.allclose(res_dict["V"], res["V"])
            assert np.allclose(res_dict["Q"], res["Q"])
            assert np.array_equal(res_dict["politica"], res["politica"])
    finally:
        env.close()


def test_convergencia_cliff_walking_vs_iteracion_de_valores() -> None:
    """Q-Learning alcanza la ruta óptima de retorno -13 en CliffWalking-v0."""
    env = crear_entorno("cliff_walking")
    try:
        ref = iteracion_de_valores(env, gamma=0.99)
        ag = AgenteQLearning(
            alpha=0.5,
            gamma=0.99,
            epsilon=0.1,
            max_pasos_episodio=200,
            guardar_historial_cada=None,
            random_state=42,
        )
        ag.entrenar(env, episodios=500)
        ev = ag.evaluar(env, episodios=5, seed=42)

        assert ref["V"][36] == pytest.approx(-12.248, abs=1e-2) or ref["politica"][36] == 0
        assert ev["recompensa_media"] == pytest.approx(-13.0, abs=1e-9)
        assert ev["pasos_medios"] == pytest.approx(13.0, abs=1e-9)
        assert ev["tasa_exito"] == pytest.approx(1.0)
    finally:
        env.close()


def test_convergencia_frozen_lake_determinista() -> None:
    """Q-Learning alcanza el camino óptimo (6 pasos, éxito 1.0) en FrozenLake det."""
    env = crear_entorno("frozen_lake_determinista")
    try:
        ag = AgenteQLearning(
            alpha=0.5,
            gamma=0.95,
            epsilon=0.5,
            epsilon_min=0.05,
            epsilon_decay=0.99,
            desempate="aleatorio",
            guardar_historial_cada=None,
            random_state=42,
        )
        ag.entrenar(env, episodios=500)
        ev = ag.evaluar(env, episodios=5, seed=42)

        assert ev["recompensa_media"] == pytest.approx(1.0, abs=1e-9)
        assert ev["tasa_exito"] == pytest.approx(1.0)
        assert ev["pasos_medios"] == pytest.approx(6.0, abs=1e-9)
    finally:
        env.close()


def test_convergencia_frozen_lake_estocastico() -> None:
    """Q-Learning aprende una política efectiva en FrozenLake estocástico."""
    env = crear_entorno("frozen_lake_estocastico")
    try:
        ag = AgenteQLearning(
            alpha=0.1,
            gamma=0.99,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.999,
            guardar_historial_cada=None,
            random_state=42,
        )
        ag.entrenar(env, episodios=3000)
        ev = ag.evaluar(env, episodios=100, seed=42)

        assert ev["tasa_exito"] >= 0.55
        assert ev["recompensa_media"] >= 0.55
    finally:
        env.close()


def test_convergencia_taxi() -> None:
    """Q-Learning aprende política exitosa en Taxi-v3 (3000 parámetros)."""
    env = crear_entorno("taxi")
    try:
        ag = AgenteQLearning(
            alpha=0.2,
            gamma=0.99,
            epsilon=0.3,
            epsilon_min=0.01,
            epsilon_decay=0.997,
            guardar_historial_cada=None,
            random_state=42,
        )
        ag.entrenar(env, episodios=1500)
        ev = ag.evaluar(env, episodios=20, seed=42)

        assert ag.contar_parametros() == 3000
        assert ev["tasa_exito"] >= 0.80
        assert ev["recompensa_media"] > 0.0
    finally:
        env.close()
