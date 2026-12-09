# Implementación desde cero de Q-Learning tabular e Iteración de Valores.

# Este módulo implementa la clase ``AgenteQLearning`` y la función de referencia
# teórica ``iteracion_de_valores`` utilizando únicamente la biblioteca estándar de
# Python y NumPy, sin depender de librerías externas de aprendizaje por refuerzo.

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


def _validar_probabilidad_o_rango(
    valor: float,
    nombre: str,
    minimo: float,
    maximo: float,
    incluir_minimo: bool = True,
    incluir_maximo: bool = True,
) -> float:
    # Valida que un parámetro numérico finito pertenezca al rango indicado.
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise TypeError(f"{nombre} debe ser numérico, se recibió {type(valor).__name__}.")
    valor_f = float(valor)
    if not math.isfinite(valor_f):
        raise ValueError(f"{nombre} debe ser un número finito, se recibió {valor}.")
    cumple_min = valor_f >= minimo if incluir_minimo else valor_f > minimo
    cumple_max = valor_f <= maximo if incluir_maximo else valor_f < maximo
    if not (cumple_min and cumple_max):
        op_min = "[" if incluir_minimo else "("
        op_max = "]" if incluir_maximo else ")"
        raise ValueError(
            f"{nombre} debe estar en {op_min}{minimo}, {maximo}{op_max}; "
            f"se recibió {valor_f}."
        )
    return valor_f


class AgenteQLearning:
    # Agente tabular de aprendizaje por refuerzo mediante Q-Learning.

    # Implementa aprendizaje off-policy por diferencia temporal (TD) con política
    # de comportamiento epsilon-voraz y política objetivo voraz:

    #     Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]

    # Los atributos aprendidos siguen la convención de sufijo ``_`` (``Q_``,
    # ``historial_``, ``recompensas_por_episodio_``, etc.).

    TIPOS_DECAIMIENTO_VALIDOS = ("exponencial", "lineal", "ninguno")
    DESEMPATES_VALIDOS = ("primero", "aleatorio")

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 1.0,
        tipo_decaimiento: str = "exponencial",
        desempate: str = "primero",
        max_pasos_episodio: int = 1000,
        guardar_historial_cada: Optional[int] = 1,
        guardar_trayectoria: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        self.alpha = _validar_probabilidad_o_rango(
            alpha, "alpha", 0.0, 1.0, incluir_minimo=False, incluir_maximo=True
        )
        self.gamma = _validar_probabilidad_o_rango(
            gamma, "gamma", 0.0, 1.0, incluir_minimo=True, incluir_maximo=True
        )
        self.epsilon = _validar_probabilidad_o_rango(
            epsilon, "epsilon", 0.0, 1.0, incluir_minimo=True, incluir_maximo=True
        )
        self.epsilon_min = _validar_probabilidad_o_rango(
            epsilon_min,
            "epsilon_min",
            0.0,
            1.0,
            incluir_minimo=True,
            incluir_maximo=True,
        )
        self.epsilon_decay = _validar_probabilidad_o_rango(
            epsilon_decay,
            "epsilon_decay",
            0.0,
            1.0,
            incluir_minimo=False,
            incluir_maximo=True,
        )

        if tipo_decaimiento not in self.TIPOS_DECAIMIENTO_VALIDOS:
            raise ValueError(
                f"tipo_decaimiento debe ser uno de {self.TIPOS_DECAIMIENTO_VALIDOS}; "
                f"se recibió {tipo_decaimiento!r}."
            )
        if desempate not in self.DESEMPATES_VALIDOS:
            raise ValueError(
                f"desempate debe ser uno de {self.DESEMPATES_VALIDOS}; "
                f"se recibió {desempate!r}."
            )

        if isinstance(max_pasos_episodio, bool) or not isinstance(
            max_pasos_episodio, int
        ):
            raise TypeError("max_pasos_episodio debe ser un entero.")
        if max_pasos_episodio < 1:
            raise ValueError("max_pasos_episodio debe ser mayor o igual a 1.")

        if guardar_historial_cada is not None:
            if isinstance(guardar_historial_cada, bool) or not isinstance(
                guardar_historial_cada, int
            ):
                raise TypeError("guardar_historial_cada debe ser int o None.")
            if guardar_historial_cada < 0:
                raise ValueError("guardar_historial_cada debe ser >= 0 o None.")

        if not isinstance(guardar_trayectoria, bool):
            raise TypeError("guardar_trayectoria debe ser booleano.")

        if random_state is not None:
            if isinstance(random_state, bool) or not isinstance(random_state, int):
                raise TypeError("random_state debe ser un entero o None.")

        self.tipo_decaimiento = tipo_decaimiento
        self.desempate = desempate
        self.max_pasos_episodio = max_pasos_episodio
        self.guardar_historial_cada = guardar_historial_cada
        self.guardar_trayectoria = guardar_trayectoria
        self.random_state = random_state

        self.rng_: np.random.Generator = np.random.default_rng(self.random_state)
        self.epsilon_actual_: float = self.epsilon
        self.episodios_entrenados_: int = 0
        self.recompensas_por_episodio_: List[float] = []
        self.pasos_por_episodio_: List[int] = []
        self.epsilons_por_episodio_: List[float] = []
        self.historial_: List[Dict[str, Any]] = []

    def _verificar_inicializado(self) -> None:
        # Verifica que la tabla Q haya sido inicializada antes de usarla.
        if not hasattr(self, "Q_") or self.Q_ is None:
            raise RuntimeError(
                "El agente aún no ha sido inicializado o entrenado. "
                "Llame primero a inicializar_tabla_q() o entrenar()."
            )

    def inicializar_tabla_q(
        self, n_estados: int, n_acciones: int, valor_inicial: float = 0.0
    ) -> None:
        # Inicializa la tabla Q con dimensiones ``(|S|, |A|)`` y reinicia métricas.
        if isinstance(n_estados, bool) or not isinstance(n_estados, int) or n_estados < 1:
            raise ValueError("n_estados debe ser un entero >= 1.")
        if (
            isinstance(n_acciones, bool)
            or not isinstance(n_acciones, int)
            or n_acciones < 1
        ):
            raise ValueError("n_acciones debe ser un entero >= 1.")
        if isinstance(valor_inicial, bool) or not isinstance(valor_inicial, (int, float)):
            raise TypeError("valor_inicial debe ser numérico.")

        self.n_estados_ = n_estados
        self.n_acciones_ = n_acciones
        self.num_parametros_ = int(n_estados * n_acciones)
        self.Q_ = np.full(
            (n_estados, n_acciones), float(valor_inicial), dtype=np.float64
        )
        self.rng_ = np.random.default_rng(self.random_state)
        self.epsilon_actual_ = float(self.epsilon)
        self.episodios_entrenados_ = 0
        self.recompensas_por_episodio_ = []
        self.pasos_por_episodio_ = []
        self.epsilons_por_episodio_ = []
        self.historial_ = []

    def _accion_voraz(
        self, estado: int, desempate: Optional[str] = None
    ) -> int:
        # Devuelve la acción voraz en ``estado`` aplicando la regla de desempate.
        self._verificar_inicializado()
        criterio = self.desempate if desempate is None else desempate
        if criterio not in self.DESEMPATES_VALIDOS:
            raise ValueError(
                f"desempate debe ser uno de {self.DESEMPATES_VALIDOS}; "
                f"se recibió {criterio!r}."
            )
        fila = self.Q_[int(estado)]
        if criterio == "primero":
            return int(fila.argmax())

        max_val = float(fila.max())
        empatadas = np.flatnonzero(np.abs(fila - max_val) <= 1e-12)
        if len(empatadas) == 1:
            return int(empatadas[0])
        return int(self.rng_.choice(empatadas))

    def seleccionar_accion(
        self, estado: int, epsilon: Optional[float] = None
    ) -> int:
        # Selecciona una acción usando la política epsilon-voraz.
        self._verificar_inicializado()
        eps = (
            self.epsilon_actual_
            if epsilon is None
            else _validar_probabilidad_o_rango(
                epsilon, "epsilon", 0.0, 1.0, incluir_minimo=True, incluir_maximo=True
            )
        )
        if eps == 0.0:
            return self._accion_voraz(estado)
        if float(self.rng_.random()) < eps:
            return int(self.rng_.integers(0, self.n_acciones_))
        return self._accion_voraz(estado)

    def actualizar_q(
        self,
        estado: int,
        accion: int,
        recompensa: float,
        siguiente_estado: int,
        terminado: bool,
    ) -> float:
        # Aplica la regla de actualización TD de Q-Learning y devuelve el error TD.
        self._verificar_inicializado()
        s = int(estado)
        a = int(accion)
        s_sig = int(siguiente_estado)
        r = float(recompensa)

        q_actual = float(self.Q_[s, a])
        if terminado:
            objetivo_td = r
        else:
            mejor_q_siguiente = float(self.Q_[s_sig].max())
            objetivo_td = r + self.gamma * mejor_q_siguiente

        error_td = objetivo_td - q_actual
        self.Q_[s, a] = q_actual + self.alpha * error_td
        return float(error_td)

    def _decaer_epsilon(self, episodio_actual: int, total_episodios: int) -> None:
        # Actualiza ``epsilon_actual_`` tras completar un episodio.
        del episodio_actual  # Se usa paso incremental para soportar reiniciar=False.
        if self.tipo_decaimiento == "ninguno":
            return

        piso = min(self.epsilon, self.epsilon_min)
        if self.tipo_decaimiento == "exponencial":
            if self.epsilon_decay == 1.0:
                return
            self.epsilon_actual_ = max(piso, self.epsilon_actual_ * self.epsilon_decay)
            return

        # Decaimiento lineal uniforme hasta alcanzar ``piso`` al completar total_episodios.
        paso_lineal = (self.epsilon - piso) / float(max(1, total_episodios))
        self.epsilon_actual_ = max(piso, self.epsilon_actual_ - paso_lineal)

    @staticmethod
    def _reiniciar_entorno(
        entorno: Any, seed: Optional[int] = None
    ) -> Tuple[int, Dict[str, Any]]:
        # Reinicia el entorno manejando firmas con o sin argumento ``seed``.
        if seed is not None:
            try:
                resultado = entorno.reset(seed=seed)
            except TypeError:
                resultado = entorno.reset()
        else:
            resultado = entorno.reset()

        if isinstance(resultado, tuple) and len(resultado) == 2:
            estado, info = resultado
            return int(estado), dict(info) if isinstance(info, dict) else {}
        return int(resultado), {}

    def _extraer_dimensiones_entorno(self, entorno: Any) -> Tuple[int, int]:
        # Obtiene (|S|, |A|) por duck typing sin importar dependencias externas.
        if not hasattr(entorno, "observation_space") or not hasattr(
            entorno, "action_space"
        ):
            raise TypeError(
                "El entorno debe exponer 'observation_space' y 'action_space'."
            )
        obs_space = entorno.observation_space
        act_space = entorno.action_space
        if not hasattr(obs_space, "n") or not hasattr(act_space, "n"):
            raise TypeError(
                "Q-Learning tabular requiere espacios discretos con atributo '.n'."
            )
        return int(obs_space.n), int(act_space.n)

    @staticmethod
    def _es_episodio_exitoso(
        entorno: Any, estado_final: int, terminado: bool
    ) -> bool:
        # Determina si un episodio terminó alcanzando una meta y no una trampa/hoyo.
        if not terminado:
            return False
        base = getattr(entorno, "unwrapped", entorno)
        if hasattr(base, "estados_meta"):
            return int(estado_final) in base.estados_meta
        if hasattr(base, "desc") and hasattr(base, "ncol"):
            f, c = divmod(int(estado_final), int(base.ncol))
            return base.desc[f, c] in (b"G", "G")
        return True

    def entrenar(
        self,
        entorno: Any,
        episodios: int,
        reiniciar: bool = True,
        valor_inicial_q: float = 0.0,
    ) -> "AgenteQLearning":
        # Entrena el agente interactuando con ``entorno`` durante ``episodios``.
        if isinstance(episodios, bool) or not isinstance(episodios, int) or episodios < 1:
            raise ValueError("episodios debe ser un entero >= 1.")

        n_estados, n_acciones = self._extraer_dimensiones_entorno(entorno)
        if reiniciar or not hasattr(self, "Q_") or self.Q_ is None:
            self.inicializar_tabla_q(
                n_estados, n_acciones, valor_inicial=valor_inicial_q
            )
            semilla_pendiente = self.random_state
        else:
            if (n_estados, n_acciones) != self.Q_.shape:
                raise ValueError(
                    f"Las dimensiones del entorno ({n_estados}, {n_acciones}) no "
                    f"coinciden con Q_ {self.Q_.shape}."
                )
            semilla_pendiente = None

        for ep_local in range(1, episodios + 1):
            estado, _ = self._reiniciar_entorno(entorno, seed=semilla_pendiente)
            semilla_pendiente = None

            ep_global_siguiente = self.episodios_entrenados_ + 1
            debe_guardar_snap = bool(
                self.guardar_historial_cada
                and (
                    ep_global_siguiente % self.guardar_historial_cada == 0
                    or ep_local == episodios
                )
            )
            registrar_tray = self.guardar_trayectoria and debe_guardar_snap

            epsilon_ep = float(self.epsilon_actual_)
            recompensa_total = 0.0
            pasos = 0
            episodio_terminado = False
            episodio_truncado = False
            trayectoria: List[Dict[str, Any]] = []

            for paso in range(1, self.max_pasos_episodio + 1):
                accion = self.seleccionar_accion(estado)
                siguiente_estado, recompensa, terminado, truncado, _ = entorno.step(
                    accion
                )
                s_sig = int(siguiente_estado)
                r = float(recompensa)
                term = bool(terminado)
                trunc = bool(truncado)
                trunc_efectivo = trunc or (not term and paso == self.max_pasos_episodio)

                self.actualizar_q(
                    estado=estado,
                    accion=accion,
                    recompensa=r,
                    siguiente_estado=s_sig,
                    terminado=term,
                )

                recompensa_total += r
                pasos = paso

                if registrar_tray:
                    trayectoria.append(
                        {
                            "paso": paso,
                            "estado": int(estado),
                            "accion": int(accion),
                            "recompensa": r,
                            "siguiente_estado": s_sig,
                            "terminado": term,
                            "truncado": trunc_efectivo,
                        }
                    )

                estado = s_sig
                if term or trunc_efectivo:
                    episodio_terminado = term
                    episodio_truncado = trunc_efectivo
                    break

            self.episodios_entrenados_ = ep_global_siguiente
            self.recompensas_por_episodio_.append(float(recompensa_total))
            self.pasos_por_episodio_.append(int(pasos))
            self.epsilons_por_episodio_.append(epsilon_ep)

            if debe_guardar_snap:
                es_exito = self._es_episodio_exitoso(
                    entorno, estado, episodio_terminado
                )
                self.historial_.append(
                    {
                        "episodio": ep_global_siguiente,
                        "Q": self.Q_.copy(),
                        "V": self.Q_.max(axis=1).copy(),
                        "politica": self.politica(desempate="primero"),
                        "recompensa_total": float(recompensa_total),
                        "pasos": int(pasos),
                        "epsilon": epsilon_ep,
                        "terminado": bool(episodio_terminado),
                        "truncado": bool(episodio_truncado),
                        "exito": bool(es_exito),
                        "trayectoria": trayectoria if self.guardar_trayectoria else [],
                    }
                )

            self._decaer_epsilon(ep_local, episodios)

        return self

    def politica(self, desempate: str = "primero") -> np.ndarray:
        # Retorna la política voraz aprendida como arreglo 1D de enteros.
        self._verificar_inicializado()
        if desempate not in self.DESEMPATES_VALIDOS:
            raise ValueError(
                f"desempate debe ser uno de {self.DESEMPATES_VALIDOS}; "
                f"se recibió {desempate!r}."
            )
        if desempate == "primero":
            return np.argmax(self.Q_, axis=1).astype(np.int64)
        return np.array(
            [self._accion_voraz(s, desempate=desempate) for s in range(self.n_estados_)],
            dtype=np.int64,
        )

    def valores_estado(self) -> np.ndarray:
        # Retorna el valor estimado V(s) = max_a Q(s, a) para cada estado.
        self._verificar_inicializado()
        return np.max(self.Q_, axis=1).astype(np.float64)

    def evaluar(
        self,
        entorno: Any,
        episodios: int = 100,
        max_pasos: Optional[int] = None,
        seed: Optional[int] = None,
        criterio_exito: Optional[Callable[[float, float, bool], bool]] = None,
    ) -> Dict[str, Any]:
        # Evalúa la política voraz actual (epsilon=0) sin modificar la tabla Q.
        self._verificar_inicializado()
        if isinstance(episodios, bool) or not isinstance(episodios, int) or episodios < 1:
            raise ValueError("episodios debe ser un entero >= 1.")

        limite_pasos = self.max_pasos_episodio if max_pasos is None else int(max_pasos)
        if limite_pasos < 1:
            raise ValueError("max_pasos debe ser >= 1.")

        politica_voraz = self.politica(desempate="primero")
        recompensas: List[float] = []
        pasos_lista: List[int] = []
        exitos = 0
        terminaciones = 0
        trayectoria_ejemplo: List[Dict[str, Any]] = []

        semilla_pendiente = self.random_state if seed is None else seed
        for ep in range(episodios):
            estado, _ = self._reiniciar_entorno(entorno, seed=semilla_pendiente)
            semilla_pendiente = None

            recompensa_ep = 0.0
            ultima_recompensa = 0.0
            pasos_ep = 0
            terminado_ep = False

            for paso in range(1, limite_pasos + 1):
                accion = int(politica_voraz[estado])
                siguiente_estado, recompensa, terminado, truncado, _ = entorno.step(
                    accion
                )
                s_sig = int(siguiente_estado)
                r = float(recompensa)
                term = bool(terminado)
                trunc = bool(truncado)
                trunc_efectivo = trunc or (not term and paso == limite_pasos)

                recompensa_ep += r
                ultima_recompensa = r
                pasos_ep = paso

                if ep == 0:
                    trayectoria_ejemplo.append(
                        {
                            "paso": paso,
                            "estado": int(estado),
                            "accion": accion,
                            "recompensa": r,
                            "siguiente_estado": s_sig,
                            "terminado": term,
                            "truncado": trunc_efectivo,
                        }
                    )

                estado = s_sig
                if term or trunc_efectivo:
                    terminado_ep = term
                    break

            recompensas.append(recompensa_ep)
            pasos_lista.append(pasos_ep)
            if terminado_ep:
                terminaciones += 1

            if criterio_exito is not None:
                es_exito = bool(
                    criterio_exito(recompensa_ep, ultima_recompensa, terminado_ep)
                )
            else:
                es_exito = self._es_episodio_exitoso(entorno, estado, terminado_ep)
            if es_exito:
                exitos += 1

        arr_rec = np.asarray(recompensas, dtype=np.float64)
        arr_pasos = np.asarray(pasos_lista, dtype=np.float64)
        return {
            "recompensa_media": float(np.mean(arr_rec)),
            "recompensa_std": float(np.std(arr_rec)),
            "pasos_medios": float(np.mean(arr_pasos)),
            "tasa_exito": float(exitos / episodios),
            "tasa_terminacion": float(terminaciones / episodios),
            "recompensas": recompensas,
            "trayectoria_ejemplo": trayectoria_ejemplo,
        }

    def contar_parametros(self) -> int:
        # Retorna el número exacto de parámetros entrenables ``|S| * |A|``.
        self._verificar_inicializado()
        return int(self.n_estados_ * self.n_acciones_)


def iteracion_de_valores(
    entorno_o_modelo: Any,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iteraciones: int = 10_000,
    n_estados: Optional[int] = None,
    n_acciones: Optional[int] = None,
) -> Dict[str, Any]:
    # Calcula la función de valor y política óptimas mediante Iteración de Valores.

    # Acepta un entorno tabular con tabla de transiciones ``P`` (directa o en
    # ``entorno.unwrapped.P``) o directamente el diccionario ``P[s][a]`` junto con
    # ``n_estados`` y ``n_acciones``.
    gamma_val = _validar_probabilidad_o_rango(
        gamma, "gamma", 0.0, 1.0, incluir_minimo=True, incluir_maximo=True
    )
    theta_val = _validar_probabilidad_o_rango(
        theta, "theta", 0.0, 1.0, incluir_minimo=False, incluir_maximo=True
    )
    if (
        isinstance(max_iteraciones, bool)
        or not isinstance(max_iteraciones, int)
        or max_iteraciones < 1
    ):
        raise ValueError("max_iteraciones debe ser un entero >= 1.")

    if isinstance(entorno_o_modelo, dict):
        P = entorno_o_modelo
        if n_estados is None or n_acciones is None:
            raise ValueError(
                "Cuando se pasa un diccionario P explícito, debe indicar "
                "n_estados y n_acciones."
            )
        num_s = int(n_estados)
        num_a = int(n_acciones)
    else:
        base = getattr(entorno_o_modelo, "unwrapped", entorno_o_modelo)
        if not hasattr(base, "P"):
            raise AttributeError(
                "El entorno proporcionado no expone el modelo de transición 'P'."
            )
        P = base.P
        num_s = (
            int(base.observation_space.n)
            if n_estados is None
            else int(n_estados)
        )
        num_a = (
            int(base.action_space.n)
            if n_acciones is None
            else int(n_acciones)
        )

    V = np.zeros(num_s, dtype=np.float64)
    Q = np.zeros((num_s, num_a), dtype=np.float64)

    convergio = False
    delta_final = float("inf")
    iteraciones_realizadas = 0

    for it in range(1, max_iteraciones + 1):
        iteraciones_realizadas = it
        V_nuevo = np.zeros(num_s, dtype=np.float64)
        for s in range(num_s):
            q_s = np.zeros(num_a, dtype=np.float64)
            for a in range(num_a):
                acum = 0.0
                for prob, s_sig, recompensa, terminado in P[s][a]:
                    futuro = 0.0 if terminado else gamma_val * float(V[int(s_sig)])
                    acum += float(prob) * (float(recompensa) + futuro)
                q_s[a] = acum
            V_nuevo[s] = float(np.max(q_s))

        delta_final = float(np.max(np.abs(V_nuevo - V)))
        V = V_nuevo
        if delta_final < theta_val:
            convergio = True
            break

    for s in range(num_s):
        for a in range(num_a):
            acum = 0.0
            for prob, s_sig, recompensa, terminado in P[s][a]:
                futuro = 0.0 if terminado else gamma_val * float(V[int(s_sig)])
                acum += float(prob) * (float(recompensa) + futuro)
            Q[s, a] = acum

    politica_optima = np.argmax(Q, axis=1).astype(np.int64)

    return {
        "V": V,
        "Q": Q,
        "politica": politica_optima,
        "iteraciones": int(iteraciones_realizadas),
        "convergio": bool(convergio),
        "delta_final": float(delta_final),
    }
