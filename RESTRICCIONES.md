# Restricciones del Proyecto — Grupo 3: Aprendizaje por Refuerzo (Q-Learning)

> Documento normativo basado en [`Guia_trabajo_grupal_fin_de_ciclo_2026_2s.pdf`](./Guia_trabajo_grupal_fin_de_ciclo_2026_2s.pdf) y [`CONTEXTO.md`](./CONTEXTO.md). Todo integrante del grupo debe respetar estas reglas en código, experimentos, informe y defensa.

---

## 1. Restricciones de librerías (permitido vs. prohibido)

| Ámbito | Permitido | Prohibido |
| --- | --- | --- |
| **Dentro de `src/modelo_propio.py`** | Python estándar, `numpy`, `pandas` y `matplotlib` *(para Q-Learning tabular basta Python estándar + `numpy`)*. | Cualquier librería o función que ya implemente el algoritmo (`stable-baselines3`, `scikit-learn`, `gensim`, `torch`, `tensorflow`, `keras`, `ray[rllib]`, etc.). |
| **Fuera del modelo propio** | `gymnasium` para los entornos de aprendizaje por refuerzo (`Cliff Walking`, `Frozen Lake`, `Taxi`), `streamlit` (o `gradio`) para el simulador interactivo, `pytest` para verificación y `jupyter` para cuadernos. *(Nota: aunque la guía permite `scikit-learn` fuera del modelo únicamente para `load_*`/`make_*`, dividir datos y métricas, en el Grupo 3 se excluye de `requirements.txt` porque no se requiere).* | Importar librerías de RL preconstruidas o delegar el entrenamiento/política a agentes externos en experimentos, pruebas o simulador. |

> **Sanción explícita (Sección 8 de la guía):** Un modelo propio que llame internamente a una implementación existente se considera **no presentado** en los componentes **C3** y **C4**.

---

## 2. Restricciones de interfaz del modelo propio (`src/modelo_propio.py`)

- Implementar la clase `AgenteQLearning` con **tabla $Q$ en NumPy**.
- Recibir todos los hiperparámetros en el constructor (`__init__`) e incluir el parámetro `random_state` para reproducibilidad.
- Exponer los métodos requeridos por la ficha del Grupo 3 (equivalentes a la interfaz estándar de `scikit-learn` en el tema):
  - `entrenar(entorno, episodios)`
  - `politica()`
  - Registro de la recompensa por episodio.
- Guardar los atributos aprendidos terminados en guion bajo (`_`), por ejemplo `q_table_`, `recompensas_episodio_`, `politica_`.
- Mantener un historial de ejecución (p. ej. `historial_`) episodio a episodio para alimentar el simulador interactivo.
- **Reto adicional del Grupo 3:** implementar el cálculo de la política óptima mediante **iteración de valores** (*Value Iteration*) como referencia teórica.

---

## 3. Restricciones de ejecución y entorno

- **100 % offline:** Los datos, configuraciones y entornos deben poder ejecutarse **sin conexión a internet**.
- **Semillas fijadas:** Todas las pruebas, experimentos y demostraciones deben fijar explícitamente las semillas (`random_state` / `seed`).
- **Tiempo máximo de ejecución:** La demostración completa del proyecto debe ejecutarse en **menos de 2 minutos** en un portátil común.
- **Dependencias versionadas:** Toda librería usada debe constar en [`requirements.txt`](./requirements.txt) con su versión exacta.
- **Verificación de entornos Gymnasium:** Confirmar el identificador exacto según la versión instalada de `gymnasium` para `CliffWalking` (`CliffWalking-v0` o `CliffWalking-v1`), `FrozenLake-v1` (con y sin `is_slippery`) y `Taxi-v3`.

---

## 4. Restricciones por componente obligatorio (C1–C6)

- **Orden estricto:** Los seis componentes deben desarrollarse en orden `C1 → C2 → C3 → C4 → C5 → C6`. **C1 (descripción y usos) siempre se presenta antes que C2 (fundamento matemático)**, tanto en el informe como en la presentación.
- **C1 (Descripción y usos):** Incluir **al menos 3 aplicaciones reales documentadas** (de preferencia una del ámbito local o de la ingeniería de software).
- **C2 y C4 (Ejemplo resuelto a mano y verificación):**
  - El ejemplo a mano debe usar datos pequeños (p. ej. una cuadrícula $3 \times 3$) mostrando al menos una iteración completa.
  - El código propio debe **reproducir exactamente** el ejemplo resuelto a mano de C2.
  - Debe pasar **pruebas unitarias** que verifiquen sus propiedades básicas (dimensiones de la tabla $Q$, actualización TD, comportamiento con $\varepsilon = 0$, reproducibilidad).
  - El grupo debe conocer y demostrar el **conteo exacto de parámetros aprendidos** a partir de la configuración ($|\mathcal{S}| \times |\mathcal{A}|$).
- **C5 (Experimentación controlada):**
  - Cada experimento debe partir de una **pregunta** explícita.
  - Cambiar **una sola variable a la vez**.
  - Repetirse con **varias semillas** y reportar **media y desviación estándar**.
  - Cubrir los 5 experimentos mínimos de la ficha del Grupo 3 (ruta en *Cliff Walking* vs. óptima, efecto de $\alpha$/$\gamma$/$\varepsilon$, $\varepsilon$ fijo vs. decaimiento, recompensa media con varias semillas y *Frozen Lake* determinista vs. estocástico).
- **C6 / E4 (Simulador):**
  - Construido en **Streamlit** o **Gradio**, ejecutable con **un solo comando** indicado en `README.md`.
  - Mostrar cuadrícula con tabla $Q$ como **mapa de calor**, **flechas de la política** mejorando episodio a episodio, **animación del agente** y controles para los hiperparámetros principales.

---

## 5. Restricciones de entregables, Git, LaTeX y defensa

- **Informe en LaTeX (E1):**
  - Usar la **misma plantilla y estructura del primer trabajo grupal** (del aula virtual), considerando la retroalimentación recibida.
  - Seguir obligatoriamente las **12 secciones mínimas de la Tabla 2** (incluyendo referencias académicas en formato **IEEE** y **Anexo** con roles, aporte concreto de cada integrante y enlace al repositorio).
- **Repositorio Git (E2):**
  - Respetar la estructura mínima de la **Tabla 3**.
  - Debe contener **contribuciones (*commits*) verificables de todos los integrantes**.
- **Presentación (E3):**
  - Máximo **15 diapositivas**, almacenada dentro de `presentacion/`.
  - Debe **iniciar con la descripción y los usos del modelo (C1)**.
- **Uso de herramientas de IA y defensa presencial:**
  - Las herramientas de IA pueden usarse como apoyo, pero **cada integrante debe poder explicar y modificar en vivo cualquier parte del código** (0,40 pts de la rúbrica).
  - En la defensa se realizarán preguntas individuales al azar y se evaluará la capacidad de **predecir y justificar el efecto de un cambio antes de ejecutarlo**.
