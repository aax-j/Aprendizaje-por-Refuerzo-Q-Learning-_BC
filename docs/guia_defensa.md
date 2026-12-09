# Guía de Defensa Presencial — Grupo 3: Aprendizaje por Refuerzo (Q-Learning)

**Asignatura:** Base de Conocimiento (`2026-2s`) · ESPOCH – FIE – EIS  
**Responsable de coordinación y QA:** Persona 3  
**Cobertura de la rúbrica (`Presentación y defensa = 1,00 / 3,00 pts`):**
- **0,40 pts:** Modificaciones solicitadas en vivo por el docente, ejecutadas y explicadas con fundamento.
- **0,20 pts:** Predicción correcta y justificada del efecto de un cambio antes de ejecutarlo.
- **0,25 pts:** Respuestas individuales de integrantes elegidos al azar.
- **0,15 pts:** Claridad, dominio del tema y manejo del tiempo.

> **Nota de cierre:** Esta versión base cubre todo el comportamiento teórico, la implementación (`src/modelo_propio.py`, `datos/entornos.py`) y la verificación (`tests/`). Al culminar **Persona 4 (`C5`)** y **Persona 5 (`C6`)**, se añadirán las cifras finales $\mu \pm \sigma$ de los 5 experimentos y el mapa de controles de `simulador/app.py`.

---

## 1. Matriz de predicciones antes de ejecutar (`0,20 pts`)

Antes de correr una nueva configuración en el simulador, cuaderno o terminal, cualquier integrante debe poder **predecir el cambio** y **justificarlo desde las ecuaciones**:

| Cambio propuesto | Entorno | Predicción antes de ejecutar | Justificación matemática / algorítmica |
| :--- | :--- | :--- | :--- |
| **Subir $\alpha$** (`0.1 → 0.9`) | `FrozenLake-v1` estocástico (`is_slippery=True`) | La curva de recompensa oscila con mayor varianza y puede degradar la política final. | En la regla TD $Q \leftarrow Q + \alpha(y_t - Q)$, un $\alpha$ cercano a $1$ reemplaza el promedio histórico por la última transición; en entornos con deslizamiento estocástico sobreestima o castiga en exceso por azar puntual (viola la disminución gradual de Robbins-Monro). |
| **Subir $\alpha$** (`0.1 → 0.9`) | `Cuadricula3x3` / `CliffWalking-v0` (determinista) | Converge mucho más rápido en pocos episodios sin inestabilidad grave. | Como las transiciones $P(s'\mid s,a)$ son deterministas, cada experiencia observada refleja exactamente el retorno real del camino sin ruido estocástico. |
| **Bajar $\alpha$** (`0.5 → 0.01`) | Cualquiera | El aprendizaje se vuelve lento y requiere muchos más episodios para propagar la recompensa. | Cada actualización mueve $Q(s,a)$ apenas un $1\,\%$ hacia el objetivo TD, retardando la propagación hacia atrás desde los estados meta hasta el inicio. |
| **Bajar $\gamma$** (`0.99 → 0.1` o `0.0`) | `Cuadricula3x3` / `CliffWalking-v0` | El agente se vuelve **miope**: evita penalizaciones inmediatas, pero no logra planificar rutas largas hacia la meta. | En $y_t = r + \gamma \max_{a'} Q(s',a')$, un $\gamma \approx 0$ atenúa exponencialmente las recompensas futuras ($\gamma^k$); la recompensa lejana $+10$ deja de propagarse más allá de 1 o 2 pasos. |
| **Subir $\gamma$** (`0.5 → 0.99`) | `FrozenLake-v1` estocástico | Prioriza recompensas lejanas; en `iteracion_de_valores()` aumentan las iteraciones hasta converger. | El factor de contracción de Bellman es $\gamma$: al acercarse a $1$, la razón de contracción $\gamma^k$ decrece más lento y el agente valora trayectorias largas seguras. |
| **Dejar $\varepsilon$ fijo alto** (`0.3`, `tipo_decaimiento="ninguno"`) | `CliffWalking-v0` | Durante el entrenamiento cae repetidamente al acantilado (`-100`) y la recompensa de entrenamiento permanece baja; sin embargo, al **evaluar** con $\varepsilon=0$ sigue la ruta óptima del borde. | Porque Q-Learning es ***off-policy***: la política de comportamiento ($\varepsilon$-voraz) explora y cae al acantilado, pero la actualización usa $\max_{a'} Q(s',a')$ (política objetivo voraz) manteniendo el valor óptimo junto al borde. |
| **Fijar $\varepsilon = 0{,}0$ desde el inicio** ($Q_0 = 0$) | `CliffWalking-v0` / `FrozenLake-v1` | El agente no explora rutas alternativas y queda atrapado explotando la acción inicial por desempate. | Sin probabilidad de exploración ni inicialización optimista, `seleccionar_accion()` ejecuta siempre `_accion_voraz()`, que con $Q_0=0$ elige sistemáticamente el índice `0`. |
| **Usar $\varepsilon$ con decaimiento** (`exponencial` o `lineal`) vs. $\varepsilon$ fijo | `CliffWalking-v0` / `Taxi-v3` | Al inicio explora igual que $\varepsilon$ fijo, pero al final del entrenamiento el retorno acumulado sube y se estabiliza. | Al reducir $\varepsilon_e$ hacia $\varepsilon_{\min}$, disminuyen los pasos aleatorios subóptimos una vez que la tabla $Q$ ya identificó la ruta de mayor valor. |
| **Activar `is_slippery=True`** (frente a `False`) | `FrozenLake-v1` | Baja la tasa de éxito (de $100\,\%$ hacia $\sim 69\,\%$), sube la desviación estándar entre semillas y el agente prefiere rutas conservadoras alejadas de los hoyos `H`. | Con probabilidad $1/3$ de deslizarse perpendicularmente, el valor esperado $\sum P(s'\mid s,a)[\dots]$ penaliza acercarse a un hoyo incluso si la intención era bordealo recto. |
| **Cambiar `desempate`** de `"aleatorio"` a `"primero"` ($Q_0 = 0$) | `FrozenLake-v1` determinista | La tasa de éxito cae a $0\,\%$ si no hay exploración suficiente al comienzo. | En `FrozenLake-v1` todas las celdas normales dan $r=0$; con $Q=0$ y `desempate="primero"`, el índice `0` es **Izquierda (`←`)**, por lo que el agente choca repetidamente contra el borde izquierdo. |
| **Inicialización optimista** (`valor_inicial_q=+5.0`, $\varepsilon=0$) | `Cuadricula3x3` | Incluso con $\varepsilon=0$, el agente explora todas las acciones no probadas al comienzo. | Al probar una acción que entrega $r=-1$, su valor $Q$ baja de $+5$ a un número menor, quedando por debajo de las acciones aún no visitadas ($+5$), forzando exploración sistemática. |

---

## 2. Recetario de modificaciones en vivo (`0,40 pts`)

Todas las piezas del algoritmo están desacopladas en métodos cortos dentro de [`src/modelo_propio.py`](../src/modelo_propio.py) y [`datos/entornos.py`](../datos/entornos.py). Tras cualquier edición en vivo, ejecutar `.\.venv\Scripts\python.exe -m pytest -v` para comprobar que las invariantes sigan intactas (o explicar qué prueba cambia si se modificó la regla matemática).

| Qué pide el docente en vivo | Archivo y ubicación exacta | Cambio concreto a realizar | Qué verificar / explicar al ejecutar |
| :--- | :--- | :--- | :--- |
| **Cambiar regla de desempate** | `src/modelo_propio.py` → `_accion_voraz()` (línea `180`) | Alternar `desempate="primero"` vs. `"aleatorio"` al instanciar `AgenteQLearning` o ajustar el umbral `1e-12` de empate. | En `FrozenLake-v1` determinista, `"aleatorio"` rompe el sesgo hacia la acción `0` (`←`) y permite converger. |
| **Convertir Q-Learning en SARSA (*on-policy*)** | `src/modelo_propio.py` → `actualizar_q()` (línea `219`) y `entrenar()` (línea `311`) | Pasar la siguiente acción real `a_sig = self.seleccionar_accion(s_sig)` dentro de `entrenar()` y sustituir `self.Q_[s_sig].max()` por `self.Q_[s_sig, a_sig]` en `actualizar_q()`. | **Predicción clave:** en `CliffWalking-v0` con $\varepsilon=0{,}1$, SARSA aprende la **ruta segura superior** (alejándose del acantilado), a diferencia de Q-Learning que aprende la ruta óptima pegada al borde. |
| **Cambiar política de exploración (Softmax / Boltzmann)** | `src/modelo_propio.py` → `seleccionar_accion()` (línea `201`) | Calcular `logits = (self.Q_[estado] - self.Q_[estado].max()) / tau` (restando el máximo por estabilidad numérica), `probs = np.exp(logits) / np.sum(np.exp(logits))` y muestrear con `self.rng_.choice(self.n_acciones_, p=probs)`. | A diferencia de $\varepsilon$-voraz uniforme, las acciones malas se prueban con menor probabilidad que las casi óptimas; controlar división por cero si $\tau \to 0$. |
| **Agregar nuevo esquema de decaimiento (p. ej. inverso $1/(1+k\cdot e)$)** | `src/modelo_propio.py` → `TIPOS_DECAIMIENTO_VALIDOS` (línea `52`) y `_decaer_epsilon()` (línea `245`) | Añadir `"inverso"` a `TIPOS_DECAIMIENTO_VALIDOS` y agregar rama usando `self.episodios_entrenados_`: `max(piso, self.epsilon / (1.0 + k * ep))`. | La exploración cae rápido en los primeros episodios y conserva una cola suave en episodios tardíos. |
| **Registrar una métrica nueva en `historial_`** | `src/modelo_propio.py` → `entrenar()` (líneas `311`–`426`) | Capturar `err_td = self.actualizar_q(...)` en cada paso, promediar `abs(err_td)` del episodio y agregar `"error_td_medio"` al diccionario de `self.historial_.append(...)`. | Permite graficar la caída del error TD hacia `0` conforme $Q$ converge a $Q^*$. |
| **Ajustar tolerancia o $\gamma$ en Iteración de Valores** | `src/modelo_propio.py` → `iteracion_de_valores()` (línea `546`) | Cambiar `theta` (ej. `1e-2` vs. `1e-9`) o `gamma` al invocar la función. | Un `theta` más laxo reduce las iteraciones (`iteraciones`), pero puede dejar un residuo de Bellman mayor; un $\gamma$ menor reduce iteraciones pero cambia $\pi^*$. |
| **Modificar mapa o recompensas del tablero $3\times 3$** | `datos/entornos.py` → `CONFIG_EJEMPLO_3X3` (línea `21`) o `Cuadricula3x3.__init__()` (línea `75`) | Pasar kwargs al instanciar `Cuadricula3x3(estados_obstaculo=(3,), recompensa_trampa=-20.0)` (preferible instanciar con kwargs para no romper `test_ejemplo_a_mano.py`). | Si se bloquea una celda o se cambia la penalización, la política óptima de `iteracion_de_valores()` y de `AgenteQLearning` se adapta rodeando el obstáculo. |

---

## 3. Banco de preguntas individuales al azar (`0,25 pts`)

Cada integrante debe poder responder en 30–60 segundos cualquiera de estas preguntas:

1. **(C1) ¿En qué se diferencia Q-Learning del aprendizaje supervisado?**  
   No recibe un dataset fijo $(X, y)$ con la "acción correcta" etiquetada; aprende por prueba y error a partir de recompensas escalares diferidas interactuando con el entorno.
2. **(C1) Mencione tres aplicaciones reales documentadas de Q-Learning.**  
   Pruebas automatizadas de interfaces gráficas (*AutoBlackTest*, Mariani et al., 2012), auto-escalado autonómico de máquinas virtuales en la nube (Dutreilh et al., 2011) y control adaptativo de semáforos urbanos (Abdulhai et al., 2003).
3. **(C2) ¿Qué representa cada elemento de la tupla MDP $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$?**  
   Estados $\mathcal{S}$, acciones $\mathcal{A}$, probabilidades de transición $P(s'\mid s,a)$, función de recompensa $R(s,a,s')$ y factor de descuento $\gamma \in [0, 1)$.
4. **(C2) ¿Por qué se dice que Q-Learning es *model-free*, *value-based* y *off-policy*?**  
   *Model-free* porque no necesita conocer $P$ ni $R$; *value-based* porque estima $Q(s,a)$ y deriva $\pi(s)=\arg\max_a Q(s,a)$; *off-policy* porque actúa explorando con $\varepsilon$-voraz pero actualiza hacia $\max_{a'} Q(s',a')$ (política objetivo voraz).
5. **(C2) ¿Cuándo garantiza el teorema de Watkins y Dayan convergencia hacia $Q^*$?**  
   En un MDP finito y estacionario con recompensas acotadas, si todos los pares $(s,a)$ se visitan infinitas veces y $\alpha_t$ cumple las condiciones de Robbins-Monro ($\sum \alpha_t = \infty$ y $\sum \alpha_t^2 < \infty$).
6. **(C3) ¿Por qué `actualizar_q()` distingue `terminado` (`terminated`) de `truncado` (`truncated`)?**  
   Si `terminado=True` el episodio llegó a un estado terminal (meta o trampa) y no hay valor futuro, por lo que $y_t = r$. Si `truncado=True` solo se alcanzó el límite máximo de pasos y el estado siguiente sigue teniendo valor futuro, así que debe conservar $\gamma \max_{a'} Q(s',a')$.
7. **(C3) ¿Qué librerías usa `src/modelo_propio.py` y cómo garantizan que no llama a implementaciones externas?**  
   Solo biblioteca estándar de Python (`__future__`, `math`, `typing`) y `numpy`. Además, `tests/test_modelo_propio.py` audita automáticamente las importaciones mediante `ast.parse`.
8. **(C4) ¿Cuántos parámetros aprende el modelo y cuántos tiene en cada entorno?**  
   Exactamente $|\mathcal{S}| \times |\mathcal{A}|$ entradas en la tabla `Q_`: **36** en `Cuadricula3x3` ($9\times 4$), **64** en `FrozenLake-v1` ($16\times 4$), **192** en `CliffWalking-v0` ($48\times 4$) y **3000** en `Taxi-v3` ($500\times 6$). Si se añade 1 acción a `CliffWalking-v0`, sube en $+48$ parámetros ($48\times 5 = 240$).
9. **(C4) ¿Cómo demuestran que el código coincide con el ejemplo resuelto a mano?**  
   `tests/test_ejemplo_a_mano.py` ejecuta exactamente los 3 episodios controlados de la Sección `C2` sobre `Cuadricula3x3` y verifica cada error TD intermedio y la matriz final (`-0.875`, `-0.750`, `-5.000`, `1.500`, `7.500` y $31$ ceros) con tolerancia $10^{-12}$.
10. **(C5) ¿Por qué repiten cada experimento con 10 semillas y reportan $\mu \pm \sigma$?**  
    Para evitar conclusiones engañosas producto de una sola corrida afortunada o desfavorable debido al azar de la exploración $\varepsilon$-voraz y la estocasticidad del entorno (Henderson et al., 2018).
11. **(C5) ¿Por qué en `CliffWalking-v0` Q-Learning elige el camino pegado al acantilado aunque a veces caiga mientras entrena?**  
    Porque optimiza el retorno de la política voraz ($\max_{a'} Q$), que es $-13$ por el borde frente a $-17$ por la ruta superior; las caídas ocurren solo por la exploración $\varepsilon$ de la política de comportamiento.
12. **(Metodología / C6) ¿Qué aporta la `(Q)` en CRISP-ML(Q) y cómo se conecta con el simulador?**  
    Integra aseguramiento de calidad basado en riesgos en cada fase (ast de imports, suite `pytest` como compuerta previa a C5/C6, reproducibilidad por semillas). El simulador consume `AgenteQLearning.historial_` (copias independientes de `Q`, `V`, `politica` y `trayectoria`) sin duplicar el algoritmo.

---

## 4. Guion rápido de ejecución para la defensa (`< 2 min`)

> **Orden obligatorio de exposición:** iniciar siempre por **C1 (Descripción y usos)** antes que **C2 (Fundamento matemático)**, y respetar el límite de **15 diapositivas**.

Comandos verificados desde la raíz del repositorio (100 % *offline*):

```powershell
# 1. Ejecutar suite de verificación C4 (42 pruebas en ~2-4 s)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Verificar entornos offline y conteo de parámetros
.\.venv\Scripts\python.exe -c "from datos.entornos import verificar_entornos_offline; import pprint; pprint.pprint(verificar_entornos_offline())"

# 3. Lanzar el simulador interactivo (confirmar comando único final con Persona 5)
.\.venv\Scripts\streamlit.exe run simulador/app.py
```
