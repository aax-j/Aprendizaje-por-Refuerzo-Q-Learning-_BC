# Reproducción paso a paso del ejemplo resuelto a mano (C2 y C4) en Cuadricula3x3.

from __future__ import annotations

from typing import Any, Dict, List

from datos.entornos import Cuadricula3x3, obtener_metadatos_entorno
from src.modelo_propio import AgenteQLearning


def construir_traza_ejemplo_c2() -> List[Dict[str, Any]]:
    # Reproduce paso a paso los 3 episodios controlados de C2 llamando directamente
    # a Cuadricula3x3 y AgenteQLearning.actualizar_q() sin duplicar fórmulas.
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
        meta = obtener_metadatos_entorno(env)
        secuencias = [
            (1, [1, 1, 2, 2], "Ruta rodeando la trampa hacia la meta (+10)"),
            (2, [1, 1, 2, 2], "Segunda pasada: propagación hacia atrás desde s=5 a s=2"),
            (3, [1, 2], "Caída en la celda trampa P (s=4, recompensa -10)"),
        ]

        pasos_traza: List[Dict[str, Any]] = [
            {
                "indice": 0,
                "episodio": 0,
                "paso_ep": 0,
                "descripcion": "Estado inicial: tabla Q₀ inicializada en ceros (36 parámetros).",
                "estado": 0,
                "accion": None,
                "recompensa": 0.0,
                "siguiente_estado": 0,
                "terminado": False,
                "q_antes": 0.0,
                "max_q_sig": 0.0,
                "error_td": 0.0,
                "q_despues": 0.0,
                "Q": agente.Q_.copy(),
                "V": agente.valores_estado().copy(),
                "politica": agente.politica(desempate="primero").copy(),
                "meta": meta,
            }
        ]

        idx_global = 0
        for num_ep, acciones, desc_ep in secuencias:
            estado, _ = env.reset()
            for num_paso, accion in enumerate(acciones, start=1):
                idx_global += 1
                q_antes = float(agente.Q_[estado, accion])
                s_sig, recompensa, terminado, _, _ = env.step(accion)
                max_q_sig = 0.0 if terminado else float(agente.Q_[s_sig].max())
                error_td = agente.actualizar_q(
                    estado=estado,
                    accion=accion,
                    recompensa=recompensa,
                    siguiente_estado=s_sig,
                    terminado=terminado,
                )
                q_despues = float(agente.Q_[estado, accion])
                pasos_traza.append(
                    {
                        "indice": idx_global,
                        "episodio": num_ep,
                        "paso_ep": num_paso,
                        "descripcion": desc_ep,
                        "estado": int(estado),
                        "accion": int(accion),
                        "recompensa": float(recompensa),
                        "siguiente_estado": int(s_sig),
                        "terminado": bool(terminado),
                        "q_antes": q_antes,
                        "max_q_sig": max_q_sig,
                        "error_td": float(error_td),
                        "q_despues": q_despues,
                        "Q": agente.Q_.copy(),
                        "V": agente.valores_estado().copy(),
                        "politica": agente.politica(desempate="primero").copy(),
                        "meta": meta,
                    }
                )
                estado = int(s_sig)
        return pasos_traza
    finally:
        env.close()
