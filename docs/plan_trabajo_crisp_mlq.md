# Plan de Trabajo Metodológico CRISP-ML(Q) — Grupo 3 (Q-Learning)

**Institución:** ESPOCH – FIE – EIS · Carrera de Ingeniería de Software (Séptimo semestre)  
**Asignatura:** Base de Conocimiento (`2026-2s`) — Docente: Isaac Torres  
**Responsable de coordinación y QA:** Persona 3 (*Coordinación y metodología + Verificación QA*)  
**Marco de referencia:** CRISP-ML(Q) (Studer et al., *Machine Learning and Knowledge Extraction*, 2021, DOI: `10.3390/make3020020`), [`CONTEXTO.md`](../CONTEXTO.md) y [`RESTRICCIONES.md`](../RESTRICCIONES.md).

---

## 1. Adaptación de las 6 fases de CRISP-ML(Q) al estudio experimental

A diferencia de un proyecto supervisado con un conjunto de datos estático, el aprendizaje por refuerzo tabular genera su experiencia mediante interacción directa con Procesos de Decisión de Markov (MDP). El ciclo **CRISP-ML(Q)** incorpora aseguramiento de calidad (*Quality Assurance*, `Q`) en cada transición entre fases para mitigar riesgos de no reproducibilidad, errores de actualización TD o incumplimiento de restricciones de implementación desde cero.

| Fase CRISP-ML(Q) | Alcance en el Grupo 3 | Componentes / Entregables | Criterio de calidad (`Q`) | Estado actual |
| :--- | :--- | :--- | :--- | :---: |
| **1. Comprensión del problema y datos/entornos** | Definición intuitiva, aplicaciones reales, formalización MDP $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$, Bellman, TD y ejemplo manual $3\times 3$. | `C1`, `C2`, `03_descripcion_usos.tex`, `04_fundamento_teorico.tex`, `referencias.bib` | Orden estricto `C1 → C2`, $\ge 3$ aplicaciones reales documentadas, ejemplo $3\times 3$ cerrado y trazable. | **Completada** |
| **2. Ingeniería de entornos (*offline*)** | Construcción de `Cuadricula3x3` sincronizada con `C2` y verificación local de `CliffWalking-v0`, `FrozenLake-v1` y `Taxi-v3` en `gymnasium==1.0.0`. | `datos/entornos.py`, `datos/README.md`, `requirements.txt` | Ejecución 100 % *offline*, IDs exactos verificados y consistencia de codificación de acciones. | **Completada** |
| **3. Ingeniería del modelo desde cero** | Implementación propia de `AgenteQLearning` (interfaz común, `_`, `historial_`) e `iteracion_de_valores` como oráculo teórico. | `C3`, `src/modelo_propio.py`, `06_implementacion.tex` | Solo Python estándar y `numpy==2.4.0` (verificado por AST); cero librerías prohibidas. | **Completada (con fixes QA)** |
| **4. Evaluación (Verificación QA + Experimentación)** | **4A:** Reproducción exacta del ejemplo $3\times 3$, pruebas unitarias, conteo $|\mathcal{S}|\times|\mathcal{A}|$ y convergencia básica.<br>**4B:** 5 experimentos controlados con 10 semillas. | **4A:** `C4`, `tests/`, `07_verificacion.tex`<br>**4B:** `C5`, `notebooks/experimentos.ipynb`, `datos/resultados/`, `08_experimentos_resultados.tex` | **4A:** 42/42 pruebas `pytest` en verde (`3,40 s`).<br>**4B:** Una sola variable por vez, 10 semillas `[0..9]`, media $\pm$ DE. | **4A Completada**<br>**4B Habilitada** *(Persona 4)* |
| **5. Despliegue interactivo y demostración** | Aplicación interactiva paso a paso (mapa de calor $Q$, flechas, animación y controles) + cuaderno de demostración para defensa. | `C6`, `E4` (`simulador/app.py`, `09_simulador.tex`), `notebooks/demo.ipynb` | Simulador consume `historial_` sin reimplementar Q-Learning; arranque con un comando; `demo.ipynb` `< 2 min` *offline*. | **Habilitada** *(Personas 5 y 6)* |
| **6. Monitoreo, cierre documental y defensa** | Integración de informe LaTeX IEEE, presentación $\le 15$ láminas iniciando con `C1`, auditoría Git (`E2`) y guía de defensa. | `E1`, `E2`, `E3`, `README.md`, `docs/guia_defensa.md`, `11_anexo.tex` | Commits reales de los 6 integrantes, PDF sin errores ni citas rotas, dominio colectivo para cambios en vivo. | **En progreso** |

---

## 2. Matriz oficial de roles (Tabla 1) y reparto para 6 personas

> La columna **Integrante** permanece como `*Por asignar*` hasta el cierre final de integración en [`README.md`](../README.md) e `informe/secciones/11_anexo.tex`.

| Persona | Rol oficial (Tabla 1) | Responsabilidad y alcance | Archivos principales | Integrante | Estado |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Persona 1** | Descripción y fundamento | Redacción de `C1` y `C2`, citas iniciales IEEE y traza controlada $3\times 3$. | `03_descripcion_usos.tex`, `04_fundamento_teorico.tex`, `referencias.bib` | *Por asignar* | Entregado |
| **Persona 2** | Implementación desde cero | `AgenteQLearning`, `iteracion_de_valores`, `Cuadricula3x3` y entornos *offline*. | `src/`, `datos/entornos.py`, `datos/README.md`, `06_implementacion.tex` | *Por asignar* | Entregado *(con fixes QA)* |
| **Persona 3** | Coordinación y metodología **+** Verificación (QA) | Plan CRISP-ML(Q), control Git/restricciones (`E2`), suite `pytest` (`C4`), guía de defensa, `05` y `07`. | `docs/`, `README.md`, `requirements.txt`, `.gitignore`, `tests/`, `05_metodologia.tex`, `07_verificacion.tex` | *Por asignar* | Base completada *(cierre final pendiente)* |
| **Persona 4** | Experimentación y análisis | Diseño y ejecución de los 5 experimentos mínimos (`C5`) con 10 semillas y reporte $\mu \pm \sigma$. | `notebooks/experimentos.ipynb`, `datos/resultados/`, `informe/figuras/`, `informe/tablas/`, `08_experimentos_resultados.tex` | *Por asignar* | Habilitado *(luz verde QA)* |
| **Persona 5** | Simulador | App interactiva en Streamlit (`C6`/`E4`) consumiendo `historial_`, capturas y sección `09`. | `simulador/app.py`, `informe/figuras/`, `09_simulador.tex` | *Por asignar* | Habilitado *(luz verde QA)* |
| **Persona 6** | Documentación | Plantilla oficial LaTeX (`E1`), `01`/`02`/`10`/`11`, `demo.ipynb` (`< 2 min`) y presentación (`E3`, $\le 15$ slides). | `informe/main.tex`, `plantilla/`, `01`, `02`, `10`, `11_anexo.tex`, `notebooks/demo.ipynb`, `presentacion/` | *Por asignar* | Pendiente de insumos |

---

## 3. Protocolo experimental acordado para Persona 4 (`C5`)

Para garantizar rigor estadístico y coherencia directa entre [`informe/secciones/05_metodologia.tex`](../informe/secciones/05_metodologia.tex) y los resultados de `C5`, todo experimento debe cumplir las reglas siguientes:

1. **Semillas oficiales fijadas:** usar exactamente las **10 semillas** `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` (pasadas tanto a `AgenteQLearning(..., random_state=s)` como a `evaluar(..., seed=s)` y al `reset(seed=s)` cuando aplique).
2. **Aislamiento de variables:** formular una **pregunta explícita** por experimento y modificar **una sola variable a la vez**, manteniendo fijos los demás hiperparámetros de línea base.
3. **Métricas obligatorias ($\mu \pm \sigma$):** reportar en tablas y gráficas (bandas de desviación estándar) la **recompensa acumulada media**, **tasa de éxito** (episodios terminados en meta, no en trampa/hoyo ni truncados), **pasos medios por episodio** y comparación contra la política óptima de `iteracion_de_valores()`.
4. **Evaluación voraz sin fuga de entrenamiento:** medir el desempeño final mediante `agente.evaluar(...)` (que fija $\varepsilon=0$ y no modifica `Q_`).
5. **Los 5 experimentos mínimos obligatorios:**
   - **Exp. 1:** Ruta aprendida en `CliffWalking-v0` frente a la ruta óptima calculada con `iteracion_de_valores`.
   - **Exp. 2:** Efecto individual de $\alpha$, $\gamma$ y $\varepsilon$ sobre convergencia y estabilidad.
   - **Exp. 3:** $\varepsilon$ fijo frente a $\varepsilon$ con decaimiento (exponencial y lineal).
   - **Exp. 4:** Variabilidad entre las 10 semillas (curvas de recompensa media por episodio con banda $\mu \pm \sigma$).
   - **Exp. 5:** Entorno determinista frente a estocástico en `FrozenLake-v1` (`is_slippery=False` vs. `is_slippery=True`).

> **Nota técnica crítica detectada en QA para `Exp. 5` (`FrozenLake-v1`):**  
> En `FrozenLake-v1` determinista todas las transiciones otorgan recompensa $0{,}0$ excepto entrar en la meta ($+1{,}0$), y la acción `0` corresponde a **Izquierda (`←`)**. Con tabla $Q$ inicializada en ceros y `desempate="primero"`, un agente tiende a elegir repetidamente `←` contra el borde izquierdo y puede quedarse estancado con $0\,\%$ de éxito. Para evitar sesgo por desempate determinista en recompensas dispersas, usar `desempate="aleatorio"` (o documentar explícitamente la comparación entre ambos criterios).

---

## 4. Compuertas de calidad (`Q`) y registro de hallazgos

### 4.1 Entorno reproducible y compuerta `C4` (aprobada)
- **Entorno estándar:** Python `3.11.8` en `.venv` con versiones exactas de [`requirements.txt`](../requirements.txt) validadas sin conflictos (`pip check`: *No broken requirements found*).
- **Auditoría de código propio:** verificación automática por árbol sintáctico (`ast`) confirmando que [`src/modelo_propio.py`](../src/modelo_propio.py) importa únicamente `__future__`, `math`, `typing` y `numpy`.
- **Suite `pytest`:** **42/42 pruebas aprobadas** en **3,40 s** *offline* (`3` en [`tests/test_ejemplo_a_mano.py`](../tests/test_ejemplo_a_mano.py) y `39` en [`tests/test_modelo_propio.py`](../tests/test_modelo_propio.py)).

### 4.2 Defectos corregidos durante QA y pendientes de integración
- **[Resuelto en `src/modelo_propio.py`]** `_decaer_epsilon()` bloqueaba el decaimiento `"lineal"` cuando `epsilon_decay` mantenía su valor por defecto `1.0`; se restringió esa guarda al modo `"exponencial"`.
- **[Resuelto en `src/modelo_propio.py`]** `entrenar()` y `evaluar()` no marcaban `truncado=True` en `historial_` ni en el último paso de `trayectoria` al agotarse `max_pasos_episodio` en entornos sin límite interno como `CliffWalking-v0`; corregido manteniendo intacto el *bootstrapping* TD.
- **[Resuelto en `datos/README.md`]** Sección 4 actualizada para reflejar la sincronización confirmada de `CONFIG_EJEMPLO_3X3` con `C2`.
- **[Pendiente para integración en `E1` — Persona 6]** [`informe/secciones/06_implementacion.tex`](../informe/secciones/06_implementacion.tex) incluye actualmente preámbulo standalone (`\documentclass`, `\begin{document}`) y tablas con `\textwidth` en lugar de `\columnwidth`; deberá limpiarse al ensamblar `informe/main.tex` con la plantilla oficial en doble columna.

---

## 5. Checklist de cierre (`E2` — Auditoría final antes de entregar)

- [x] Entorno virtual Python 3.11 + `requirements.txt` validados sin conflictos (`pip check`).
- [x] Suite `tests/` ejecutada al 100 % (`42 passed` en `< 5 s`, 100 % *offline*).
- [x] Secciones `03`, `04`, `05`, `06` y `07` redactadas y referencias DOI añadidas a `referencias.bib`.
- [ ] `notebooks/experimentos.ipynb`, CSVs, figuras, tablas y `08_experimentos_resultados.tex` entregados por Persona 4 (`C5`).
- [ ] `simulador/app.py`, capturas, comando único y `09_simulador.tex` entregados por Persona 5 (`C6`/`E4`).
- [x] `docs/guia_defensa.md` redactada en versión base (pendiente de añadir cifras finales de `C5` y mapa de controles de `C6` al cierre).
- [ ] Plantilla oficial cargada en `informe/plantilla/`, `06_implementacion.tex` adaptado a fragmento doble columna, `main.tex` compilando sin errores ni referencias rotas (`E1`).
- [ ] `notebooks/demo.ipynb` cronometrado en `< 2 minutos` *offline* y presentación $\le 15$ diapositivas iniciando con `C1` en `presentacion/` (`E3`).
- [ ] Nombres reales de los 6 integrantes en [`README.md`](../README.md) y `11_anexo.tex`, comando único del simulador documentado y **commits verificables de los 6 integrantes** en Git (`E2`).
