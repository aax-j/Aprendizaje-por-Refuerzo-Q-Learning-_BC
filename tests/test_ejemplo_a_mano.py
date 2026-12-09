# Pruebas de verificación (C4) — Reproducción exacta del ejemplo resuelto a mano (C2).

from __future__ import annotations

import numpy as np
import pytest

from datos.entornos import CONFIG_EJEMPLO_3X3, Cuadricula3x3
from src.modelo_propio import AgenteQLearning, iteracion_de_valores


def test_configuracion_cuadricula_3x3_sincronizada_con_c2() -> None:
    """Verifica que Cuadricula3x3 coincide exactamente con la especificación de C2."""
    env = Cuadricula3x3()
    try:
        assert env.filas == 3
        assert env.columnas == 3
        assert env.observation_space.n == 9
        assert env.action_space.n == 4
        assert env.estado_inicial == 0
        assert env.estados_meta == frozenset({8})
        assert env.estados_trampa == frozenset({4})
        assert env.estados_obstaculo == frozenset()
        assert env.recompensa_paso == -1.0
        assert env.recompensa_meta == 10.0
        assert env.recompensa_trampa == -10.0
        assert env.recompensa_muro == -1.0
        assert env.es_estocastico is False
        assert env.mapa_acciones == {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
        }
        assert CONFIG_EJEMPLO_3X3["estados_meta"] == (8,)
        assert CONFIG_EJEMPLO_3X3["estados_trampa"] == (4,)

        # Rebote en borde superior (acción 0) e izquierdo (acción 3) desde s=0.
        for accion_borde in (0, 3):
            obs, _ = env.reset(seed=0)
            assert obs == 0
            s_sig, r, term, trunc, _ = env.step(accion_borde)
            assert s_sig == 0
            assert r == -1.0
            assert term is False
            assert trunc is False
    finally:
        env.close()


def test_reproduccion_exacta_paso_a_paso_ejemplo_c2() -> None:
    """Reproduce paso a paso los 3 episodios controlados del ejemplo a mano de C2."""
    env = Cuadricula3x3()
    try:
        agente = AgenteQLearning(
            alpha=0.5,
            gamma=0.9,
            epsilon=0.0,
            desempate="primero",
            random_state=0,
        )
        agente.inicializar_tabla_q(
            env.observation_space.n, env.action_space.n, valor_inicial=0.0
        )

        assert agente.contar_parametros() == 36
        assert agente.Q_.shape == (9, 4)

        # Traza exacta esperada por transición:
        # (acciones_episodio, [(s, a, s_sig, r, term, error_td, q_esperado)])
        traza_c2 = [
            (
                [1, 1, 2, 2],
                [
                    (0, 1, 1, -1.0, False, -1.0, -0.50),
                    (1, 1, 2, -1.0, False, -1.0, -0.50),
                    (2, 2, 5, -1.0, False, -1.0, -0.50),
                    (5, 2, 8, 10.0, True, 10.0, 5.00),
                ],
            ),
            (
                [1, 1, 2, 2],
                [
                    (0, 1, 1, -1.0, False, -0.50, -0.75),
                    (1, 1, 2, -1.0, False, -0.50, -0.75),
                    (2, 2, 5, -1.0, False, 4.00, 1.50),
                    (5, 2, 8, 10.0, True, 5.00, 7.50),
                ],
            ),
            (
                [1, 2],
                [
                    (0, 1, 1, -1.0, False, -0.25, -0.875),
                    (1, 2, 4, -10.0, True, -10.0, -5.00),
                ],
            ),
        ]

        for acciones_ep, pasos_esperados in traza_c2:
            estado, _ = env.reset()
            assert estado == 0
            for accion, paso_esp in zip(acciones_ep, pasos_esperados):
                s_esp, a_esp, s_sig_esp, r_esp, term_esp, err_esp, q_esp = paso_esp
                assert estado == s_esp
                assert accion == a_esp

                s_sig, recompensa, terminado, truncado, _ = env.step(accion)
                assert s_sig == s_sig_esp
                assert recompensa == pytest.approx(r_esp)
                assert terminado is term_esp
                assert truncado is False

                error_td = agente.actualizar_q(
                    estado=estado,
                    accion=accion,
                    recompensa=recompensa,
                    siguiente_estado=s_sig,
                    terminado=terminado,
                )
                assert error_td == pytest.approx(err_esp, abs=1e-12)
                assert agente.Q_[estado, accion] == pytest.approx(q_esp, abs=1e-12)
                estado = s_sig

        # Matriz Q completa tras los 3 episodios (Tabla de C2).
        q_esperada = np.zeros((9, 4), dtype=np.float64)
        q_esperada[0, 1] = -0.875
        q_esperada[1, 1] = -0.750
        q_esperada[1, 2] = -5.000
        q_esperada[2, 2] = 1.500
        q_esperada[5, 2] = 7.500

        assert np.allclose(agente.Q_, q_esperada, atol=1e-12, rtol=0.0)
        for fila_no_modificada in (3, 4, 6, 7, 8):
            assert np.all(agente.Q_[fila_no_modificada] == 0.0)

        politica = agente.politica(desempate="primero")
        assert politica[2] == 2
        assert politica[5] == 2
        assert politica[0] == 0  # Desempate por menor índice entre Q=0.000.
        assert politica[1] == 0
    finally:
        env.close()


def test_cuadricula_3x3_convergencia_vs_iteracion_de_valores() -> None:
    """Comprueba que Q-Learning converge a la política óptima de Iteración de Valores."""
    env = Cuadricula3x3()
    try:
        ref = iteracion_de_valores(env, gamma=0.9, theta=1e-10)
        assert ref["convergio"] is True
        assert ref["V"][5] == pytest.approx(10.0, abs=1e-8)
        assert ref["V"][2] == pytest.approx(8.0, abs=1e-8)
        assert ref["V"][1] == pytest.approx(6.2, abs=1e-8)
        assert ref["V"][0] == pytest.approx(4.58, abs=1e-8)

        agente = AgenteQLearning(
            alpha=0.5,
            gamma=0.9,
            epsilon=0.2,
            epsilon_min=0.01,
            epsilon_decay=0.98,
            desempate="primero",
            random_state=42,
        )
        agente.entrenar(env, episodios=300)

        eval_res = agente.evaluar(env, episodios=5, seed=42)
        assert eval_res["recompensa_media"] == pytest.approx(7.0, abs=1e-9)
        assert eval_res["tasa_exito"] == pytest.approx(1.0)
        assert eval_res["pasos_medios"] == pytest.approx(4.0)

        estados_visitados = [
            paso["siguiente_estado"] for paso in eval_res["trayectoria_ejemplo"]
        ]
        assert 4 not in estados_visitados
        assert estados_visitados[-1] == 8
        assert agente.valores_estado()[0] == pytest.approx(ref["V"][0], abs=1e-2)
    finally:
        env.close()
