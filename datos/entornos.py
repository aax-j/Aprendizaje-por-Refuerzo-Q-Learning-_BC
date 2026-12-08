# Fábrica de entornos offline y entorno propio ``Cuadricula3x3``.

# Este módulo provee:
# - ``Cuadricula3x3``: entorno tabular propio compatible con la interfaz de Gymnasium,
#   parametrizable para sincronizarse exactamente con el ejemplo resuelto a mano (C2).
# - ``resolver_id_gymnasium``: resuelve dinámicamente los identificadores instalados
#   de CliffWalking, FrozenLake y Taxi según la versión de ``gymnasium``.
# - ``crear_entorno`` y ``obtener_metadatos_entorno``: interfaz unificada para
#   verificación, experimentación y simulador interactivo.

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np

# Configuración oficial de Cuadricula3x3 sincronizada con el ejemplo resuelto
# a mano en informe/secciones/04_fundamento_teorico.tex (C2). Todos los
# parámetros son inyectables al instanciar Cuadricula3x3(...) o crear_entorno().
CONFIG_EJEMPLO_3X3: Dict[str, Any] = {
    "filas": 3,
    "columnas": 3,
    "estado_inicial": 0,
    "estados_meta": (8,),
    "estados_trampa": (4,),
    "estados_obstaculo": (),
    "recompensa_paso": -1.0,
    "recompensa_meta": 10.0,
    "recompensa_trampa": -10.0,
    "recompensa_muro": None,  # Si es None, usa recompensa_paso al chocar con borde/obstáculo.
    "es_estocastico": False,
    "prob_exito": 1.0,
    "max_pasos": 50,
    "mapa_acciones": {
        0: (-1, 0),  # Arriba
        1: (0, 1),   # Derecha
        2: (1, 0),   # Abajo
        3: (0, -1),  # Izquierda
    },
    "nombres_acciones": ("Arriba", "Derecha", "Abajo", "Izquierda"),
    "simbolos_acciones": ("↑", "→", "↓", "←"),
}


class _EspacioDiscreto:
    # Espacio discreto ligero compatible con ``observation_space`` y ``action_space``.

    def __init__(self, n: int) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n debe ser un entero >= 1.")
        self.n = n

    def sample(self, rng: Optional[np.random.Generator] = None) -> int:
        generador = rng if rng is not None else np.random.default_rng()
        return int(generador.integers(0, self.n))

    def contains(self, x: Any) -> bool:
        return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    def __repr__(self) -> str:
        return f"Discrete({self.n})"


class Cuadricula3x3:
    # Entorno de cuadrícula discreta parametrizable compatible con Gymnasium.

    # Por defecto utiliza ``CONFIG_EJEMPLO_3X3`` (3x3, ``|S|=9``,
    # ``|A|=4``, 36 parámetros en la tabla Q). Expone ``observation_space``,
    # ``action_space``, ``P``, ``reset()``, ``step()`` y ``unwrapped`` para
    # integrarse tanto con ``AgenteQLearning`` como con ``iteracion_de_valores``.

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        filas: int = CONFIG_EJEMPLO_3X3["filas"],
        columnas: int = CONFIG_EJEMPLO_3X3["columnas"],
        estado_inicial: int = CONFIG_EJEMPLO_3X3["estado_inicial"],
        estados_meta: Iterable[int] = CONFIG_EJEMPLO_3X3["estados_meta"],
        estados_trampa: Iterable[int] = CONFIG_EJEMPLO_3X3["estados_trampa"],
        estados_obstaculo: Iterable[int] = CONFIG_EJEMPLO_3X3[
            "estados_obstaculo"
        ],
        recompensa_paso: float = CONFIG_EJEMPLO_3X3["recompensa_paso"],
        recompensa_meta: float = CONFIG_EJEMPLO_3X3["recompensa_meta"],
        recompensa_trampa: float = CONFIG_EJEMPLO_3X3["recompensa_trampa"],
        recompensa_muro: Optional[float] = CONFIG_EJEMPLO_3X3[
            "recompensa_muro"
        ],
        es_estocastico: bool = CONFIG_EJEMPLO_3X3["es_estocastico"],
        prob_exito: float = CONFIG_EJEMPLO_3X3["prob_exito"],
        max_pasos: Optional[int] = CONFIG_EJEMPLO_3X3["max_pasos"],
        mapa_acciones: Optional[Dict[int, Tuple[int, int]]] = None,
        nombres_acciones: Optional[Sequence[str]] = None,
        simbolos_acciones: Optional[Sequence[str]] = None,
    ) -> None:
        if filas < 1 or columnas < 1:
            raise ValueError("filas y columnas deben ser >= 1.")

        self.filas = int(filas)
        self.columnas = int(columnas)
        self.n_estados = self.filas * self.columnas

        self.mapa_acciones: Dict[int, Tuple[int, int]] = dict(
            CONFIG_EJEMPLO_3X3["mapa_acciones"]
            if mapa_acciones is None
            else mapa_acciones
        )
        self.n_acciones = len(self.mapa_acciones)
        for a in range(self.n_acciones):
            if a not in self.mapa_acciones:
                raise ValueError(
                    f"mapa_acciones debe contener claves consecutivas 0..{self.n_acciones - 1}."
                )

        self.nombres_acciones: Tuple[str, ...] = tuple(
            CONFIG_EJEMPLO_3X3["nombres_acciones"]
            if nombres_acciones is None
            else nombres_acciones
        )
        self.simbolos_acciones: Tuple[str, ...] = tuple(
            CONFIG_EJEMPLO_3X3["simbolos_acciones"]
            if simbolos_acciones is None
            else simbolos_acciones
        )

        self.estado_inicial = int(estado_inicial)
        self.estados_meta = frozenset(int(s) for s in estados_meta)
        self.estados_trampa = frozenset(int(s) for s in estados_trampa)
        self.estados_obstaculo = frozenset(int(s) for s in estados_obstaculo)

        todos_especiales = (
            {self.estado_inicial}
            | self.estados_meta
            | self.estados_trampa
            | self.estados_obstaculo
        )
        for s in todos_especiales:
            if not (0 <= s < self.n_estados):
                raise ValueError(
                    f"Estado {s} fuera de rango [0, {self.n_estados - 1}]."
                )
        if self.estados_meta & self.estados_trampa:
            raise ValueError("Un estado no puede ser meta y trampa a la vez.")
        if self.estado_inicial in (self.estados_meta | self.estados_trampa | self.estados_obstaculo):
            raise ValueError(
                "El estado inicial no puede coincidir con meta, trampa ni obstáculo."
            )

        self.recompensa_paso = float(recompensa_paso)
        self.recompensa_meta = float(recompensa_meta)
        self.recompensa_trampa = float(recompensa_trampa)
        self.recompensa_muro = (
            self.recompensa_paso if recompensa_muro is None else float(recompensa_muro)
        )

        self.es_estocastico = bool(es_estocastico)
        self.prob_exito = float(prob_exito) if self.es_estocastico else 1.0
        if not (0.0 < self.prob_exito <= 1.0):
            raise ValueError("prob_exito debe estar en (0.0, 1.0].")

        self.max_pasos = None if max_pasos is None else int(max_pasos)
        if self.max_pasos is not None and self.max_pasos < 1:
            raise ValueError("max_pasos debe ser >= 1 o None.")

        self.observation_space = _EspacioDiscreto(self.n_estados)
        self.action_space = _EspacioDiscreto(self.n_acciones)

        self.rng = np.random.default_rng()
        self.estado_actual: int = self.estado_inicial
        self.pasos_actuales: int = 0

        self.P: Dict[int, Dict[int, List[Tuple[float, int, float, bool]]]] = (
            self._construir_tabla_transiciones()
        )

    @property
    def unwrapped(self) -> "Cuadricula3x3":
        # Compatibilidad con la interfaz ``env.unwrapped`` de Gymnasium.
        return self

    def estado_a_coord(self, estado: int) -> Tuple[int, int]:
        # Convierte un índice de estado lineal en coordenadas ``(fila, columna)``.
        s = int(estado)
        if not (0 <= s < self.n_estados):
            raise ValueError(f"Estado {s} fuera de rango.")
        return divmod(s, self.columnas)

    def coord_a_estado(self, fila: int, columna: int) -> int:
        # Convierte coordenadas ``(fila, columna)`` en índice de estado lineal.
        if not (0 <= fila < self.filas and 0 <= columna < self.columnas):
            raise ValueError(f"Coordenada ({fila}, {columna}) fuera de límites.")
        return int(fila * self.columnas + columna)

    def _transicion_determinista(
        self, estado: int, accion: int
    ) -> Tuple[int, float, bool]:
        # Calcula ``(siguiente_estado, recompensa, terminado)`` para un movimiento.
        if estado in self.estados_meta or estado in self.estados_trampa:
            return estado, 0.0, True

        fila, col = self.estado_a_coord(estado)
        df, dc = self.mapa_acciones[accion]
        nf, nc = fila + df, col + dc

        choco = False
        if not (0 <= nf < self.filas and 0 <= nc < self.columnas):
            siguiente = estado
            choco = True
        else:
            candidato = self.coord_a_estado(nf, nc)
            if candidato in self.estados_obstaculo:
                siguiente = estado
                choco = True
            else:
                siguiente = candidato

        if siguiente in self.estados_meta:
            return siguiente, self.recompensa_meta, True
        if siguiente in self.estados_trampa:
            return siguiente, self.recompensa_trampa, True
        recompensa = self.recompensa_muro if choco else self.recompensa_paso
        return siguiente, recompensa, False

    def _acciones_perpendiculares(self, accion: int) -> List[int]:
        # Identifica acciones perpendiculares para dinámica estocástica.
        df, dc = self.mapa_acciones[accion]
        perpendiculares = [
            a
            for a, (adf, adc) in self.mapa_acciones.items()
            if a != accion and (df * adf + dc * adc) == 0
        ]
        if perpendiculares:
            return perpendiculares
        return [a for a in range(self.n_acciones) if a != accion]

    def _construir_tabla_transiciones(
        self,
    ) -> Dict[int, Dict[int, List[Tuple[float, int, float, bool]]]]:
        # Genera el modelo completo ``P[s][a]`` compatible con Iteración de Valores.
        P: Dict[int, Dict[int, List[Tuple[float, int, float, bool]]]] = {}
        for s in range(self.n_estados):
            P[s] = {}
            for a in range(self.n_acciones):
                if s in self.estados_meta or s in self.estados_trampa or s in self.estados_obstaculo:
                    P[s][a] = [(1.0, s, 0.0, True)]
                    continue

                if not self.es_estocastico or self.prob_exito == 1.0:
                    s_sig, r, term = self._transicion_determinista(s, a)
                    P[s][a] = [(1.0, s_sig, r, term)]
                else:
                    alternativas = self._acciones_perpendiculares(a)
                    prob_desvio = (1.0 - self.prob_exito) / float(len(alternativas))
                    transiciones: List[Tuple[float, int, float, bool]] = []
                    s_sig, r, term = self._transicion_determinista(s, a)
                    transiciones.append((self.prob_exito, s_sig, r, term))
                    for a_alt in alternativas:
                        s_alt, r_alt, term_alt = self._transicion_determinista(s, a_alt)
                        transiciones.append((prob_desvio, s_alt, r_alt, term_alt))
                    P[s][a] = transiciones
        return P

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[int, Dict[str, Any]]:
        # Reinicia el episodio al estado inicial y retorna ``(obs, info)``.
        del options
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.estado_actual = self.estado_inicial
        self.pasos_actuales = 0
        return self.estado_actual, {"prob": 1.0}

    def step(
        self, accion: int
    ) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        # Ejecuta una acción en el entorno y retorna la tupla estándar de Gymnasium.
        a = int(accion)
        if not self.action_space.contains(a):
            raise ValueError(
                f"Acción inválida {a}; debe estar en [0, {self.n_acciones - 1}]."
            )

        transiciones = self.P[self.estado_actual][a]
        if len(transiciones) == 1:
            prob, s_sig, recompensa, terminado = transiciones[0]
        else:
            probs = np.array([t[0] for t in transiciones], dtype=np.float64)
            probs /= probs.sum()
            idx = int(self.rng.choice(len(transiciones), p=probs))
            prob, s_sig, recompensa, terminado = transiciones[idx]

        self.estado_actual = int(s_sig)
        self.pasos_actuales += 1
        truncado = bool(
            not terminado
            and self.max_pasos is not None
            and self.pasos_actuales >= self.max_pasos
        )
        return (
            self.estado_actual,
            float(recompensa),
            bool(terminado),
            truncado,
            {"prob": float(prob)},
        )

    def render_texto(self) -> str:
        # Devuelve una representación ASCII de la cuadrícula actual.
        lineas: List[str] = []
        for f in range(self.filas):
            celdas: List[str] = []
            for c in range(self.columnas):
                s = self.coord_a_estado(f, c)
                if s == self.estado_actual:
                    celdas.append("A")
                elif s in self.estados_meta:
                    celdas.append("G")
                elif s in self.estados_trampa:
                    celdas.append("X")
                elif s in self.estados_obstaculo:
                    celdas.append("#")
                elif s == self.estado_inicial:
                    celdas.append("S")
                else:
                    celdas.append(".")
            lineas.append(" ".join(celdas))
        return "\n".join(lineas)

    def close(self) -> None:
        # Mantiene compatibilidad con la API de Gymnasium.
        return None


_ALIAS_ENTORNOS: Dict[str, str] = {
    "cuadricula_3x3": "cuadricula_3x3",
    "cuadricula3x3": "cuadricula_3x3",
    "3x3": "cuadricula_3x3",
    "cliff_walking": "CliffWalking",
    "cliffwalking": "CliffWalking",
    "frozen_lake": "FrozenLake",
    "frozenlake": "FrozenLake",
    "frozen_lake_determinista": "FrozenLake_det",
    "frozen_lake_estocastico": "FrozenLake_est",
    "taxi": "Taxi",
}


def resolver_id_gymnasium(nombre_base: str) -> str:
    # Resuelve dinámicamente el identificador exacto registrado en Gymnasium.

    # Por ejemplo, en ``gymnasium==1.0.0``:
    # - ``"CliffWalking"`` -> ``"CliffWalking-v0"``
    # - ``"FrozenLake"`` -> ``"FrozenLake-v1"``
    # - ``"Taxi"`` -> ``"Taxi-v3"``
    registrados = set(gym.envs.registry.keys())
    preferidos = {
        "CliffWalking": ("CliffWalking-v1", "CliffWalking-v0"),
        "FrozenLake": ("FrozenLake-v1", "FrozenLake-v0"),
        "Taxi": ("Taxi-v3", "Taxi-v2"),
    }
    if nombre_base in registrados:
        return nombre_base

    for candidato in preferidos.get(nombre_base, ()):
        if candidato in registrados:
            return candidato

    coincidencias = sorted(
        env_id
        for env_id in registrados
        if env_id.startswith(f"{nombre_base}-v") and "/" not in env_id
    )
    if coincidencias:
        return coincidencias[-1]

    raise ValueError(
        f"No se encontró ningún entorno registrado en Gymnasium para {nombre_base!r}."
    )


def crear_entorno(nombre: str, **kwargs: Any) -> Any:
    # Crea un entorno offline listo para entrenar y evaluar al agente.

    # Valores aceptados para ``nombre``:
    # - ``"cuadricula_3x3"``
    # - ``"cliff_walking"``
    # - ``"frozen_lake"`` (por defecto ``is_slippery=False`` salvo que se indique)
    # - ``"frozen_lake_determinista"`` (fuerza ``is_slippery=False``)
    # - ``"frozen_lake_estocastico"`` (fuerza ``is_slippery=True``)
    # - ``"taxi"``
    clave_normalizada = nombre.strip().lower().replace("-", "_")
    canonico = _ALIAS_ENTORNOS.get(clave_normalizada)

    if canonico == "cuadricula_3x3":
        return Cuadricula3x3(**kwargs)
    if canonico == "CliffWalking":
        opciones = dict(kwargs)
        opciones.setdefault("disable_env_checker", True)
        env_id = resolver_id_gymnasium("CliffWalking")
        return gym.make(env_id, **opciones)
    if canonico == "FrozenLake":
        opciones = {"is_slippery": False, "disable_env_checker": True}
        opciones.update(kwargs)
        env_id = resolver_id_gymnasium("FrozenLake")
        return gym.make(env_id, **opciones)
    if canonico == "FrozenLake_det":
        opciones = dict(kwargs)
        opciones["is_slippery"] = False
        opciones.setdefault("disable_env_checker", True)
        env_id = resolver_id_gymnasium("FrozenLake")
        return gym.make(env_id, **opciones)
    if canonico == "FrozenLake_est":
        opciones = dict(kwargs)
        opciones["is_slippery"] = True
        opciones.setdefault("disable_env_checker", True)
        env_id = resolver_id_gymnasium("FrozenLake")
        return gym.make(env_id, **opciones)
    if canonico == "Taxi":
        opciones = dict(kwargs)
        opciones.setdefault("disable_env_checker", True)
        env_id = resolver_id_gymnasium("Taxi")
        return gym.make(env_id, **opciones)

    # También permite pasar un ID exacto de Gymnasium (ej. "CliffWalking-v0").
    if nombre in gym.envs.registry:
        opciones = dict(kwargs)
        opciones.setdefault("disable_env_checker", True)
        return gym.make(nombre, **opciones)

    raise ValueError(
        f"Entorno desconocido {nombre!r}. Opciones válidas: "
        "'cuadricula_3x3', 'cliff_walking', 'frozen_lake', "
        "'frozen_lake_determinista', 'frozen_lake_estocastico', 'taxi'."
    )


def obtener_metadatos_entorno(
    nombre_o_entorno: Union[str, Any], **kwargs: Any
) -> Dict[str, Any]:
    # Retorna metadatos estructurales del entorno para UI, pruebas y análisis.
    creado_localmente = isinstance(nombre_o_entorno, str)
    entorno = (
        crear_entorno(nombre_o_entorno, **kwargs)
        if creado_localmente
        else nombre_o_entorno
    )

    try:
        base = getattr(entorno, "unwrapped", entorno)
        n_estados = int(base.observation_space.n)
        n_acciones = int(base.action_space.n)
        num_parametros = n_estados * n_acciones

        if isinstance(base, Cuadricula3x3):
            return {
                "nombre": "cuadricula_3x3",
                "id_entorno": f"Cuadricula{base.filas}x{base.columnas}-local",
                "n_estados": n_estados,
                "n_acciones": n_acciones,
                "num_parametros": num_parametros,
                "forma_cuadricula": (base.filas, base.columnas),
                "nombres_acciones": base.nombres_acciones,
                "simbolos_acciones": base.simbolos_acciones,
                "celdas_especiales": {
                    "inicio": [base.estado_inicial],
                    "meta": sorted(base.estados_meta),
                    "trampa": sorted(base.estados_trampa),
                    "obstaculo": sorted(base.estados_obstaculo),
                },
                "es_estocastico": base.es_estocastico,
            }

        spec = getattr(entorno, "spec", None)
        id_entorno = spec.id if spec is not None else type(base).__name__

        if "CliffWalking" in id_entorno:
            return {
                "nombre": "cliff_walking",
                "id_entorno": id_entorno,
                "n_estados": n_estados,
                "n_acciones": n_acciones,
                "num_parametros": num_parametros,
                "forma_cuadricula": tuple(getattr(base, "shape", (4, 12))),
                "nombres_acciones": ("Arriba", "Derecha", "Abajo", "Izquierda"),
                "simbolos_acciones": ("↑", "→", "↓", "←"),
                "celdas_especiales": {
                    "inicio": [int(getattr(base, "start_state_index", 36))],
                    "meta": [47],
                    "acantilado": list(range(37, 47)),
                },
                "es_estocastico": bool(getattr(base, "is_slippery", False)),
            }

        if "FrozenLake" in id_entorno:
            nrow = int(getattr(base, "nrow", 4))
            ncol = int(getattr(base, "ncol", 4))
            desc = getattr(base, "desc", None)
            inicio, metas, hoyos = [0], [n_estados - 1], []
            if desc is not None:
                inicio, metas, hoyos = [], [], []
                for f in range(nrow):
                    for c in range(ncol):
                        celda = desc[f, c].decode("utf-8") if isinstance(desc[f, c], bytes) else str(desc[f, c])
                        idx = f * ncol + c
                        if celda == "S":
                            inicio.append(idx)
                        elif celda == "G":
                            metas.append(idx)
                        elif celda == "H":
                            hoyos.append(idx)

            is_slippery = bool(
                spec.kwargs.get("is_slippery", True)
                if spec is not None and isinstance(getattr(spec, "kwargs", None), dict)
                else kwargs.get("is_slippery", True)
            )
            return {
                "nombre": "frozen_lake",
                "id_entorno": id_entorno,
                "n_estados": n_estados,
                "n_acciones": n_acciones,
                "num_parametros": num_parametros,
                "forma_cuadricula": (nrow, ncol),
                "nombres_acciones": ("Izquierda", "Abajo", "Derecha", "Arriba"),
                "simbolos_acciones": ("←", "↓", "→", "↑"),
                "celdas_especiales": {
                    "inicio": inicio,
                    "meta": metas,
                    "hoyos": hoyos,
                },
                "es_estocastico": is_slippery,
            }

        if "Taxi" in id_entorno:
            return {
                "nombre": "taxi",
                "id_entorno": id_entorno,
                "n_estados": n_estados,
                "n_acciones": n_acciones,
                "num_parametros": num_parametros,
                "forma_cuadricula": (5, 5),
                "nombres_acciones": (
                    "Sur",
                    "Norte",
                    "Este",
                    "Oeste",
                    "Recoger",
                    "Dejar",
                ),
                "simbolos_acciones": ("↓", "↑", "→", "←", "P", "D"),
                "celdas_especiales": {
                    "paradas": [(0, 0), (0, 4), (4, 0), (4, 3)],
                },
                "es_estocastico": False,
            }

        return {
            "nombre": id_entorno,
            "id_entorno": id_entorno,
            "n_estados": n_estados,
            "n_acciones": n_acciones,
            "num_parametros": num_parametros,
            "forma_cuadricula": None,
            "nombres_acciones": tuple(f"A{i}" for i in range(n_acciones)),
            "simbolos_acciones": tuple(str(i) for i in range(n_acciones)),
            "celdas_especiales": {},
            "es_estocastico": None,
        }
    finally:
        if creado_localmente and hasattr(entorno, "close"):
            entorno.close()


def verificar_entornos_offline() -> Dict[str, Dict[str, Any]]:
    # Instancia y valida todos los entornos offline requeridos por el Grupo 3.
    especificaciones = [
        ("cuadricula_3x3", {}),
        ("cliff_walking", {}),
        ("frozen_lake_determinista", {}),
        ("frozen_lake_estocastico", {}),
        ("taxi", {}),
    ]
    reporte: Dict[str, Dict[str, Any]] = {}

    for nombre, kwargs in especificaciones:
        env = crear_entorno(nombre, **kwargs)
        try:
            obs, _ = env.reset(seed=42)
            siguiente, recompensa, terminado, truncado, _ = env.step(0)
            base = getattr(env, "unwrapped", env)
            meta = obtener_metadatos_entorno(env, **kwargs)
            reporte[nombre] = {
                "id_entorno": meta["id_entorno"],
                "n_estados": meta["n_estados"],
                "n_acciones": meta["n_acciones"],
                "num_parametros": meta["num_parametros"],
                "tiene_modelo_P": hasattr(base, "P"),
                "es_estocastico": meta["es_estocastico"],
                "reset_obs": int(obs),
                "step_ok": (
                    isinstance(int(siguiente), int)
                    and isinstance(float(recompensa), float)
                    and isinstance(bool(terminado), bool)
                    and isinstance(bool(truncado), bool)
                ),
            }
        finally:
            if hasattr(env, "close"):
                env.close()

    return reporte
