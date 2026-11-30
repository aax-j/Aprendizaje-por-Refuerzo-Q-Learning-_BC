# Contexto del Proyecto — Grupo 3: Aprendizaje por Refuerzo (Q-Learning)

> Documento maestro de referencia extraído de [`Guia_trabajo_grupal_fin_de_ciclo_2026_2s.pdf`](./Guia_trabajo_grupal_fin_de_ciclo_2026_2s.pdf), adaptado específicamente al **Grupo 3**.

---

## 1. Metadatos del proyecto

| Campo | Detalle |
| --- | --- |
| **Institución** | ESPOCH – FIE – EIS |
| **Carrera / Nivel** | Ingeniería de Software · Séptimo semestre |
| **Asignatura** | Base de Conocimiento (Docente: Isaac Torres) |
| **Trabajo** | Trabajo grupal de fin de ciclo — *Tipos de aprendizaje automático: del fundamento matemático a la implementación desde cero* (`2026-2s`) |
| **Grupo asignado** | **Grupo 3 · Aprendizaje por refuerzo: Q-Learning** |
| **Documento fuente** | `Guia_trabajo_grupal_fin_de_ciclo_2026_2s.pdf` |

---

## 2. Propósito, objetivo general y resultados esperados

### Propósito del trabajo
Estudiar a fondo un tipo de aprendizaje y demostrar que el grupo entiende cómo funciona *por dentro* su algoritmo más representativo. No basta con usar una librería: se debe presentar de qué se trata el modelo y para qué se usa, explicar su fundamento, programarlo desde cero, verificar su implementación, experimentar para entender su comportamiento y construir un simulador que muestre paso a paso lo que hace.

### Objetivo general
> Explicar el propósito, los usos y el fundamento matemático de un algoritmo representativo de un tipo de aprendizaje, implementarlo desde cero en Python y validar experimentalmente su funcionamiento.

### Resultados esperados
Al terminar, cada integrante podrá:
1. Describir qué hace el modelo, qué tipo de problema resuelve y en qué casos conviene usarlo.
2. Explicar qué optimiza el algoritmo, cuáles son sus supuestos y por qué funciona.
3. Traducir ese fundamento en código propio, sin depender de una implementación existente.
4. Diseñar experimentos controlados que expliquen el efecto de los hiperparámetros y de las condiciones de los datos.
5. Predecir, antes de ejecutar, qué ocurrirá con el modelo cuando se modifica su configuración.

---

## 3. Lineamientos generales

- **Metodología:** El proyecto se organiza con las fases de **CRISP-ML(Q)** estudiadas en la asignatura, adaptadas a un estudio experimental.
- **Repositorio:** Un repositorio Git del grupo, con contribuciones (*commits*) de **todos los integrantes**.
- **Informe:** En **LaTeX**, utilizando la misma plantilla y estructura del primer trabajo grupal, considerando la retroalimentación recibida.

---

## 4. Ficha específica del Grupo 3 · Aprendizaje por refuerzo: Q-Learning

### Enfoque
Cómo un agente aprende a decidir interactuando con un entorno, sin un conjunto de datos fijo, a partir únicamente de recompensas.

### Fundamento a investigar
- **Proceso de decisión de Markov (MDP):** tupla $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$, retorno descontado y ecuación de Bellman.
- **Actualización de Q-Learning y aprendizaje por diferencia temporal (TD):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
- **Exploración frente a explotación:** política $\varepsilon$-voraz ($\varepsilon$-greedy) y su decaimiento.
- **Convergencia y dimensionalidad:** condiciones de convergencia y tamaño de la tabla $Q$ en función de los estados y las acciones ($|\mathcal{S}| \times |\mathcal{A}|$).

### Implementación desde cero requerida
- Clase `AgenteQLearning` con tabla $Q$ en **NumPy**, métodos `entrenar(entorno, episodios)`, `politica()` y registro de la recompensa por episodio (además de mantener la interfaz común: hiperparámetros en `__init__`, `random_state`, atributos aprendidos terminados en `_` e historial de ejecución para el simulador).
- **Reto adicional:** cálculo de la política óptima por **iteración de valores** (*Value Iteration*) como referencia teórica.

### Entornos sugeridos
- `Cliff Walking`, `Frozen Lake` y `Taxi` de **Gymnasium**.
- **Importante:** verificar el identificador exacto de cada entorno según la versión de `gymnasium` instalada (p. ej., `CliffWalking-v0` / `CliffWalking-v1`, `FrozenLake-v1`, `Taxi-v3`).

### Experimentos mínimos
1. Ruta aprendida en *Cliff Walking* frente a la ruta óptima.
2. Efecto de $\alpha$ (tasa de aprendizaje), $\gamma$ (factor de descuento) y $\varepsilon$ (tasa de exploración).
3. $\varepsilon$ fijo frente a $\varepsilon$ con decaimiento.
4. Recompensa media por episodio con varias semillas (reportando media y desviación estándar).
5. Entorno determinista frente a estocástico (*Frozen Lake* con y sin deslizamiento, i.e., `is_slippery=True` vs. `is_slippery=False`).

### Simulador mínimo
- Cuadrícula que muestre la tabla $Q$ como **mapa de calor** y las **flechas de la política** mejorando episodio a episodio, con **animación del agente** (acompañado de controles para los hiperparámetros principales).

---

## 5. Componentes obligatorios (en orden estricto)

Todos los grupos deben desarrollar los seis componentes siguientes en este orden exacto (en cada ficha, **C1 se presenta antes del fundamento matemático**):

### C1. Descripción y usos del modelo
Antes de entrar en las bases matemáticas, dar a conocer de qué se trata el modelo y para qué se usa:
- Qué hace el modelo, explicado en lenguaje sencillo y con un ejemplo intuitivo.
- A qué tipo de aprendizaje pertenece (**aprendizaje por refuerzo**) y qué tipo de problema resuelve (**toma de decisiones secuenciales**; indicar si alguna variante aplica a otro caso).
- Qué recibe como entrada (estados, acciones disponibles, recompensas del entorno) y qué entrega como salida (tabla $Q$ de valores estado-acción y política $\pi(s)$).
- En qué casos se usa, con **al menos tres aplicaciones reales documentadas** (de preferencia, una del ámbito local o de la ingeniería de software).
- Cuándo conviene usarlo y cuándo no: ventajas, limitaciones y supuestos sobre los datos/entorno.

### C2. Fundamento matemático
- Qué problema resuelve el algoritmo, qué función optimiza o qué criterio sigue, cuáles son sus supuestos y sus limitaciones.
- Ecuaciones principales (MDP, retorno descontado, ecuación de Bellman, regla de actualización Q-Learning, política $\varepsilon$-voraz).
- **Ejemplo resuelto a mano** con datos pequeños (por ejemplo, una **cuadrícula de $3 \times 3$**) que muestre al menos una iteración/episodio o paso completo del algoritmo con cálculos explícitos.

### C3. Implementación desde cero del algoritmo
- Implementación propia de `AgenteQLearning` (y del reto adicional de iteración de valores) cumpliendo estrictamente las reglas de la sección 6 de este documento.

### C4. Verificación de la implementación
- El código propio debe **reproducir exactamente el ejemplo resuelto a mano de C2**.
- Debe pasar **pruebas unitarias** que comprueben sus propiedades básicas (por ejemplo: dimensiones correctas de la tabla $Q$ como $|\mathcal{S}| \times |\mathcal{A}|$, actualización exacta de una transición TD, selección determinista de $\arg\max_a Q(s, a)$ cuando $\varepsilon = 0$, comportamiento reproducible con `random_state`).
- El grupo debe saber **cuántos parámetros aprende su modelo** y cómo se calcula esa cantidad a partir de su configuración (en Q-Learning tabular: $|\mathcal{S}| \times |\mathcal{A}|$ valores $Q$).

### C5. Experimentación controlada
- Estudio del efecto de los hiperparámetros ($\alpha$, $\gamma$, $\varepsilon$, decaimiento) y de las condiciones del entorno/datos (estocasticidad, tamaño, etc.) sobre el agente.
- Cada experimento debe:
  1. Partir de una **pregunta** explícita.
  2. Cambiar **una sola variable a la vez**.
  3. Repetirse con **varias semillas**.
  4. Reportar **media y desviación estándar** (tablas y gráficas).

### C6. Simulador interactivo
- Aplicación interactiva en **Streamlit** o **Gradio** que muestre el algoritmo **paso a paso**:
  - Controles para los hiperparámetros principales ($\alpha$, $\gamma$, $\varepsilon$, decaimiento, episodios, semilla, entorno/deslizamiento).
  - Visualización que evolucione por **episodio** (y paso): mapa de calor de la tabla $Q$, flechas de la política y animación del agente en la cuadrícula.

---

## 6. Reglas de implementación desde cero y requisitos técnicos

### Qué se permite y qué no

| Categoría | Regla |
| --- | --- |
| **Permitido en el modelo propio** | Python estándar, `NumPy`, `pandas` y `matplotlib`. |
| **Permitido fuera del modelo** | `scikit-learn` únicamente para cargar o generar datos (`load_*`, `make_*`), dividirlos y calcular métricas; **`Gymnasium`** para los entornos de aprendizaje por refuerzo. |
| **Prohibido en el modelo propio** | Cualquier clase o función que ya implemente el algoritmo (`sklearn`, `gensim`, `stable-baselines3`, etc.; y en redes neuronales, `autograd`, `GradientTape`, capas `nn`). |

> **Advertencia de evaluación:** Un modelo propio que llame internamente a una implementación existente se considera **no presentado** en los componentes C3 y C4.

### Interfaz común
La clase propia debe seguir la interfaz estándar tipo `scikit-learn` adaptada al tema de aprendizaje por refuerzo:
- Hiperparámetros recibidos en el constructor `__init__(..., random_state=None)`.
- Parámetro `random_state` para reproducibilidad.
- Métodos requeridos por la ficha del Grupo 3: `entrenar(entorno, episodios)` y `politica()` (equivalentes a `fit` / `predict` en el tema), además de registro de recompensa por episodio.
- Atributos aprendidos terminados en guion bajo (p. ej., `q_table_`, `recompensas_episodio_`, `politica_`).
- Atributo de historial (p. ej., `historial_`) que guarde el estado episodio a episodio (tabla $Q$, política, recompensas/trayectorias) para alimentar el simulador.

### Requisitos de ejecución
- **Offline:** Los entornos/datos deben poder ejecutarse **sin conexión a internet** (incluidos en el repositorio o generados con código).
- **Reproducibilidad:** Las semillas deben estar fijadas.
- **Tiempo de ejecución:** La demostración completa debe ejecutarse en **menos de 2 minutos** en un portátil común.
- **Dependencias:** El repositorio debe incluir un archivo `requirements.txt` con todas las dependencias y sus versiones exactas.

---

## 7. Organización del grupo y roles mínimos

Todos los integrantes deben poder explicar **cualquier parte del trabajo**, ya que en la defensa se harán preguntas individuales al azar y modificaciones en vivo. Los roles deben declararse en el informe junto con el aporte concreto de cada persona.

### Tabla 1: Roles mínimos del grupo

| Rol | Responsabilidad principal | Integrante asignado |
| --- | --- | --- |
| **Coordinación y metodología** | Plan de trabajo, fases de CRISP-ML(Q), integración de entregables, control del repositorio. | *Por asignar* |
| **Descripción y fundamento** | Descripción y usos del modelo (C1); ecuaciones, supuestos, limitaciones y ejemplo resuelto a mano (C2). | *Por asignar* |
| **Implementación desde cero** | Clase propia (`AgenteQLearning` + iteración de valores) con la interfaz común y su historial de ejecución (C3). | *Por asignar* |
| **Verificación** | Reproducción del ejemplo a mano, pruebas unitarias y conteo de parámetros (C4). | *Por asignar* |
| **Experimentación y análisis** | Diseño de experimentos, repeticiones con semillas, gráficas y conclusiones (C5). | *Por asignar* |
| **Simulador** | Aplicación interactiva en Streamlit o Gradio (C6). | *Por asignar* |
| **Documentación** | Informe en LaTeX, referencias, presentación y README del repositorio. | *Por asignar* |

---

## 8. Entregables y estructuras mínimas

### Entregables (E1–E4)
- **E1. Informe en LaTeX** con la plantilla del aula virtual y la estructura mínima de la Tabla 2.
- **E2. Repositorio** con la estructura mínima de la Tabla 3. El enlace al repositorio debe ir al final del informe.
- **E3. Presentación** de máximo **15 diapositivas**, incluida en el repositorio (`presentacion/`). Debe iniciar con la descripción y los usos del modelo (**C1**).
- **E4. Simulador** ejecutable con **un solo comando**, documentado en el `README.md`.

### Tabla 2: Estructura mínima del informe (LaTeX)

| Sección | Contenido esperado |
| --- | --- |
| **Resumen** | Problema, algoritmo, método y principales hallazgos. |
| **Introducción** | Tipo de aprendizaje, motivación y objetivos. |
| **Descripción y usos del modelo** | Qué hace, tipo de problema que resuelve, entradas y salidas, aplicaciones, ventajas y limitaciones (C1). |
| **Fundamento teórico** | Ecuaciones, supuestos y ejemplo resuelto a mano (C2). |
| **Metodología** | Fases de CRISP-ML(Q) aplicadas, datos/entornos, diseño de experimentos, semillas y métricas. |
| **Implementación** | Diseño de la clase propia, decisiones de implementación y fragmentos clave de código (C3). |
| **Verificación** | Reproducción del ejemplo a mano, pruebas unitarias y número de parámetros del modelo (C4). |
| **Experimentos y resultados** | Gráficas y tablas con media y desviación estándar (C5). |
| **Simulador** | Capturas y descripción de lo que muestra (C6). |
| **Discusión y conclusiones** | Interpretación con base en el fundamento, limitaciones y trabajo futuro. |
| **Referencias** | Fuentes académicas citadas en formato **IEEE**. |
| **Anexo** | Roles y aporte de cada integrante; enlace al repositorio. |

### Tabla 3: Estructura mínima del repositorio

| Ruta | Contenido |
| --- | --- |
| `README.md` | Descripción, integrantes, instalación y cómo ejecutar todo (incluido el comando único del simulador). |
| `requirements.txt` | Dependencias con sus versiones. |
| `src/modelo_propio.py` | Implementación desde cero de `AgenteQLearning` (y referencia teórica) con la interfaz común. |
| `tests/` | Pruebas unitarias y reproducción del ejemplo a mano. |
| `notebooks/experimentos.ipynb` | Experimentos controlados de C5. |
| `notebooks/demo.ipynb` | Cuaderno de demostración para la defensa: carga de entorno/datos, entrenamiento y resultados del modelo propio. |
| `simulador/app.py` | Simulador interactivo en Streamlit o Gradio. |
| `datos/` | Datos usados, o el código que los genera (configuraciones/escenarios offline si aplica). |
| `presentacion/` | Diapositivas de la defensa (máximo 15 diapositivas, iniciando con C1). |

---

## 9. Rúbrica de evaluación y consideraciones finales

### Tabla 4: Rúbrica desglosada (Total: 3,00 puntos)

| Criterio | Indicador | Puntaje |
| --- | --- | --- |
| **Presentación y defensa** | Modificaciones solicitadas en vivo por el docente: se implementan y ejecutan correctamente, y los resultados se explican con fundamento | 0,40 |
| | Predicción correcta y justificada del efecto de un cambio antes de ejecutarlo | 0,20 |
| | Respuestas individuales de integrantes elegidos al azar | 0,25 |
| | Claridad, dominio del tema y manejo del tiempo | 0,15 |
| **Contenido de la investigación** | Descripción y usos del modelo, fundamento matemático y ejemplo resuelto a mano (C1 y C2) | 0,25 |
| | Implementación desde cero y verificación (C3 y C4) | 0,35 |
| | Experimentación controlada y análisis (C5) | 0,25 |
| | Simulador interactivo (C6) | 0,15 |
| **Forma del informe** | Estructura según la plantilla y la Tabla 2 | 0,30 |
| | Redacción técnica, figuras y tablas | 0,30 |
| | Referencias académicas en formato IEEE | 0,20 |
| | Repositorio ordenado y reproducible (`README`, `requirements`, commits de todos) | 0,20 |
| **Total** | | **3,00** |

### Consideraciones finales
- Un modelo propio que llame internamente a una implementación existente se considera **no presentado** en los componentes C3 y C4.
- Las herramientas de IA pueden usarse como apoyo, pero **cada integrante debe poder explicar y modificar en vivo cualquier parte del código**.

---

## 10. Checklist de seguimiento del proyecto (Grupo 3)

### Organización y metodología
- [ ] Asignar los 7 roles mínimos de la Tabla 1 y documentar el plan bajo CRISP-ML(Q).
- [ ] Inicializar el repositorio Git con la estructura de la Tabla 3 y verificar commits de todos los integrantes.
- [ ] Verificar versiones locales de Python, NumPy, Matplotlib, Streamlit/Gradio y Gymnasium (anotar los IDs exactos de `CliffWalking`, `FrozenLake` y `Taxi`) y fijar `requirements.txt`.

### C1 y C2 · Descripción y fundamento matemático
- [ ] Redactar C1 (qué hace, ejemplo intuitivo, aprendizaje por refuerzo / decisiones secuenciales, entradas/salidas, $\ge 3$ aplicaciones reales documentadas, ventajas/limitaciones/supuestos).
- [ ] Redactar C2 (MDP $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$, retorno descontado, Bellman, actualización Q-Learning TD, $\varepsilon$-voraz y decaimiento, convergencia y tamaño $|\mathcal{S}| \times |\mathcal{A}|$).
- [ ] Resolver a mano un ejemplo pequeño (p. ej. cuadrícula $3 \times 3$) mostrando al menos una iteración completa paso a paso.

### C3 y C4 · Implementación desde cero y verificación
- [ ] Implementar `AgenteQLearning` en `src/modelo_propio.py` usando solo Python estándar y NumPy (`entrenar`, `politica`, historial por episodio, `random_state`, atributos con `_`).
- [ ] Implementar el reto adicional: cálculo de la política óptima mediante **iteración de valores** (*Value Iteration*).
- [ ] Crear pruebas en `tests/` que reproduzcan exactamente el ejemplo a mano de C2 y validen propiedades básicas y conteo de parámetros ($|\mathcal{S}| \times |\mathcal{A}|$).

### C5 y C6 · Experimentación y simulador
- [ ] Diseñar y ejecutar en `notebooks/experimentos.ipynb` los 5 experimentos mínimos con múltiples semillas (media $\pm$ desviación estándar, una variable a la vez).
- [ ] Construir en `simulador/app.py` el simulador en Streamlit o Gradio con cuadrícula, mapa de calor de $Q$, flechas de política, animación episodio a episodio y controles de hiperparámetros.
- [ ] Preparar `notebooks/demo.ipynb` verificando ejecución 100 % offline en $< 2$ minutos.

### Entregables finales (E1–E4)
- [ ] Completar informe en LaTeX (Tabla 2, citas IEEE, Anexo con roles y enlace al repositorio).
- [ ] Elaborar presentación (`presentacion/`, máx. 15 diapositivas, iniciando con C1).
- [ ] Verificar `README.md` con comando único para lanzar el simulador y repasar defensa individual / modificaciones en vivo con todo el equipo.
