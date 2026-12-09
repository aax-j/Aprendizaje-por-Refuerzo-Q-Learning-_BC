# Módulo `datos/` — Entornos *Offline* para Q-Learning (Grupo 3)

## 1. Por qué no hay un dataset tabular fijo

En Aprendizaje por Refuerzo (RL), el agente no aprende a partir de un conjunto estático de pares $(X, y)$ almacenados en CSV, sino **interactuando paso a paso con un Proceso de Decisión de Markov (MDP)**. Cada experiencia $(s_t, a_t, r_{t+1}, s_{t+1})$ se genera dinámicamente mediante `entorno.reset()` y `entorno.step(accion)`, funcionando **100% *offline*** en memoria local sin acceso a internet.

---

## 2. Entornos verificados en `gymnasium==1.0.0`

Los identificadores exactos fueron verificados directamente en la instalación local de `gymnasium==1.0.0` mediante `resolver_id_gymnasium()` y `verificar_entornos_offline()`:

| Clave en `crear_entorno()` | ID exacto verificado | $\|S\|$ (Estados) | $\|A\|$ (Acciones) | Parámetros $\|S\| \times \|A\|$ | Dinámica | Límite de pasos por defecto |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `"cuadricula_3x3"` | `Cuadricula3x3-local` | 9 | 4 | **36** | Determinista (configurable) | 50 (`max_pasos`) |
| `"frozen_lake_determinista"` | `FrozenLake-v1` (`is_slippery=False`) | 16 | 4 | **64** | Determinista | 100 (`spec.max_episode_steps`) |
| `"frozen_lake_estocastico"` | `FrozenLake-v1` (`is_slippery=True`) | 16 | 4 | **64** | Estocástica ($1/3$ deseada, $1/3$ izq., $1/3$ der.) | 100 (`spec.max_episode_steps`) |
| `"cliff_walking"` | `CliffWalking-v0` | 48 | 4 | **192** | Determinista | `None` (controlado por `max_pasos_episodio` del agente) |
| `"taxi"` | `Taxi-v3` | 500 | 6 | **3000** | Determinista | 200 (`spec.max_episode_steps`) |

### Codificación de acciones (¡cuidado al graficar flechas!)

Las asignaciones enteras de acciones **no son iguales** entre `CliffWalking-v0` y `FrozenLake-v1`. Use siempre `obtener_metadatos_entorno()` para dibujar políticas en el simulador o en figuras:

* **`Cuadricula3x3` (por defecto) y `CliffWalking-v0`:** `0: ↑ (Arriba)`, `1: → (Derecha)`, `2: ↓ (Abajo)`, `3: ← (Izquierda)`.
* **`FrozenLake-v1`:** `0: ← (Izquierda)`, `1: ↓ (Abajo)`, `2: → (Derecha)`, `3: ↑ (Arriba)`.
* **`Taxi-v3`:** `0: ↓ (Sur)`, `1: ↑ (Norte)`, `2: → (Este)`, `3: ← (Oeste)`, `4: Recoger (Pickup)`, `5: Dejar (Dropoff)`.

### Recompensas clave

* **`CliffWalking-v0`:** $-1$ por paso normal; $-100$ al caer en el acantilado (celdas `37..46`, reinicia en estado `36` sin terminar el episodio); estado meta `47`.
* **`FrozenLake-v1`:** $+1.0$ al alcanzar la meta `G` (estado `15`); $0.0$ en hielo `F` y hoyos `H` (estados `5, 7, 11, 12`, terminales).
* **`Taxi-v3`:** $-1$ por paso, $+20$ por entrega exitosa, $-10$ por ejecutar `Recoger`/`Dejar` de forma ilegal.

---

## 3. Uso rápido

```python
from datos.entornos import crear_entorno, obtener_metadatos_entorno
from src.modelo_propio import AgenteQLearning, iteracion_de_valores

env = crear_entorno("cliff_walking")
meta = obtener_metadatos_entorno(env)
print(meta["id_entorno"], meta["num_parametros"])  # CliffWalking-v0 192

agente = AgenteQLearning(alpha=0.5, gamma=0.99, epsilon=0.1, random_state=42)
agente.entrenar(env, episodios=500)

referencia = iteracion_de_valores(env, gamma=0.99)
print("Política óptima (VI):", referencia["politica"])
```

---

## 4. Sincronización confirmada con Persona 1 ($C_2$ — Ejemplo $3 \times 3$ a mano)

La configuración `CONFIG_EJEMPLO_3X3` en `datos/entornos.py` quedó sincronizada exactamente con el ejemplo resuelto a mano en `informe/secciones/04_fundamento_teorico.tex` ($C_2$):

| Parámetro en `Cuadricula3x3` | Valor oficial | Descripción |
| :--- | :---: | :--- |
| `filas`, `columnas` | `3`, `3` | Cuadrícula $3 \times 3$ ($|S|=9$, $|A|=4 \implies 36$ parámetros) |
| `estado_inicial` | `0` (`(0, 0)`) | Celda de inicio `S` |
| `estados_meta` | `(8,)` (`(2, 2)`) | Celda objetivo terminal `G` |
| `estados_trampa` | `(4,)` (`(1, 1)`) | Celda de penalización terminal `P` |
| `estados_obstaculo` | `()` | Sin muros internos bloqueados `#` |
| `recompensa_paso` | `-1.0` | Recompensa por transición a celda normal |
| `recompensa_meta` | `+10.0` | Recompensa al alcanzar `G` (terminal) |
| `recompensa_trampa` | `-10.0` | Recompensa al caer en `P` (terminal) |
| `recompensa_muro` | `None` (usa `-1.0`) | Chocar con un borde mantiene el estado con recompensa `-1.0` |
| `mapa_acciones` | `0:↑, 1:→, 2:↓, 3:←` | Orden numérico exacto de acciones `0..3` |
| Traza controlada ($C_2$) | $\alpha=0.5$, $\gamma=0.9$, $Q_0=0$, `desempate="primero"` | Episodios `[1, 1, 2, 2]`, `[1, 1, 2, 2]` y `[1, 2]` verificados en `tests/test_ejemplo_a_mano.py` |

La clase `Cuadricula3x3(...)` sigue aceptando todos sus parámetros por constructor en caso de requerir mapas personalizados en pruebas o experimentos adicionales.
