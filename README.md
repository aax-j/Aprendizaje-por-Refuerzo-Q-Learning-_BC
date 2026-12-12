# Proyecto Fin de Ciclo — Grupo 3: Aprendizaje por Refuerzo (Q-Learning)

**ESPOCH – FIE – EIS · Carrera de Ingeniería de Software · Séptimo semestre**  
**Asignatura:** Base de Conocimiento (`2026-2s`) — Docente: Isaac Torres  

- Contexto completo de la guía: [`CONTEXTO.md`](./CONTEXTO.md)
- Reglas, librerías permitidas y sanciones: [`RESTRICCIONES.md`](./RESTRICCIONES.md)
- Dependencias permitidas: [`requirements.txt`](./requirements.txt)

---

## 0. Guía rápida: ¿qué son Roles, `Cx` y `Ex`?

| Término | Significado | Para qué sirve |
| --- | --- | --- |
| **Roles** *(Tabla 1)* | Los **7 puestos de trabajo** oficiales del equipo | Define **quién** hace cada parte (en nuestro equipo de **6 personas**, la Persona 3 une *Coordinación* y *Verificación QA*). |
| **`Cx` (`C1`–`C6`)** *(Sección 3)* | Los **6 componentes obligatorios** técnicos | Define **qué contenido** hay que construir, siempre en orden `C1 → C2 → C3 → C4 → C5 → C6`. |
| **`Ex` (`E1`–`E4`)** *(Sección 7)* | Los **4 entregables finales** | Define **qué productos** se entregan al docente: `E1` Informe LaTeX, `E2` Repositorio Git, `E3` Presentación (máx. 15 slides) y `E4` Simulador ejecutable con un comando. |

---

## 1. Reparto para 6 personas (cubriendo los 7 roles de la Tabla 1)

> **Regla de defensa:** aunque el trabajo se divide entre 6 personas para producirlo sin cuellos de botella, **todos los integrantes deben poder explicar y modificar en vivo cualquier parte del código o análisis** cuando el docente pregunte al azar.  
> En `informe/secciones/11_anexo.tex` deben quedar declarados los **7 roles oficiales de la Tabla 1** con el nombre y aporte concreto de cada integrante.

| Persona | Rol(es) oficial(es) (Tabla 1) | `Cx` / `Ex` que cubre | Carpetas y archivos principales | Nombre del integrante |
| --- | --- | --- | --- | --- |
| **Persona 1** | Descripción y fundamento | `C1`, `C2` | `03_descripcion_usos.tex`, `04_fundamento_teorico.tex` | *Por asignar* |
| **Persona 2** | Implementación desde cero | `C3` | `src/`, `datos/`, `06_implementacion.tex` | *Por asignar* |
| **Persona 3** | Coordinación y metodología + Verificación (QA) | `CRISP-ML(Q)`, `E2` (Git), `C4` | `docs/`, `README.md`, `requirements.txt`, `.gitignore`, `tests/`, `05_metodologia.tex`, `07_verificacion.tex` | *Por asignar* |
| **Persona 4** | Experimentación y análisis | `C5` | `notebooks/experimentos.ipynb`, `datos/resultados/`, `informe/figuras/`, `informe/tablas/`, `08_experimentos_resultados.tex` | *Por asignar* |
| **Persona 5** | Simulador | `C6`, `E4` | `simulador/app.py`, `informe/figuras/` (capturas), `09_simulador.tex` | Allison Jaramillo |
| **Persona 6** | Documentación | `E1`, `E3`, Demo | `informe/main.tex`, `referencias.bib`, `plantilla/`, `01_resumen.tex`, `02_introduccion.tex`, `10_discusion_conclusiones.tex`, `11_anexo.tex`, `notebooks/demo.ipynb`, `presentacion/` | *Por asignar* |

---

## 2. Ficha detallada por persona (qué toca, qué hace, qué entrega y qué explica)

### Persona 1 · Descripción y fundamento (`C1` y `C2`)
- **Rol oficial (Tabla 1):** Descripción y fundamento.
- **Componentes / entregables que toca:** `C1`, `C2` (y aporta base de `C1` para `E3`).
- **Carpetas y archivos que toca:**
  - `informe/secciones/03_descripcion_usos.tex` *(C1)*
  - `informe/secciones/04_fundamento_teorico.tex` *(C2)*
  - `informe/referencias.bib` *(en coordinación con Persona 6 para agregar las citas IEEE de C1 y C2)*
- **Qué investiga y qué hace:**
  - **C1 (obligatorio antes que C2):** investiga cómo explicar Q-Learning en lenguaje sencillo con un ejemplo intuitivo; identifica el tipo de aprendizaje (**aprendizaje por refuerzo**) y problema (**toma de decisiones secuenciales**); define entradas (estados, acciones, recompensas) y salidas (tabla $Q$ y política $\pi$); documenta **al menos 3 aplicaciones reales** (preferiblemente una local o de ingeniería de software); y detalla ventajas, limitaciones y supuestos.
  - **C2:** investiga el **Proceso de Decisión de Markov** $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$, el retorno descontado $G_t$, la ecuación de **Bellman**, la regla TD $Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max_{a'} Q(s',a') - Q(s,a)]$, la política $\varepsilon$-voraz con decaimiento, condiciones de convergencia y tamaño $|\mathcal{S}| \times |\mathcal{A}|$.
  - Diseña y resuelve **a mano** paso a paso un ejemplo pequeño (p. ej. **cuadrícula $3 \times 3$**) mostrando al menos una iteración completa con valores exactos.
- **Qué tiene que entregar al grupo:**
  - Textos LaTeX completos de `03_descripcion_usos.tex` y `04_fundamento_teorico.tex` con sus fuentes en formato IEEE.
  - La especificación exacta del ejemplo $3 \times 3$ (mapa, recompensas, $\alpha$, $\gamma$, secuencia de pasos y tabla $Q$ final calculada a mano) y el resumen de `C1` para abrir la presentación (`E3`).
- **Qué debe poder explicar en la defensa:**
  - Qué hace Q-Learning, cuándo usarlo o no, por qué es *off-policy*, qué significa cada término de la ecuación TD y cómo se calcula paso a paso el ejemplo resuelto a mano.
- **Conexiones:** recibe lineamientos de **Persona 3**; entrega las reglas matemáticas y el ejemplo $3 \times 3$ a **Persona 2** y **Persona 3** (para pruebas C4), y entrega sus `.tex` y contenido de `C1` a **Persona 6**.

---

### Persona 2 · Implementación desde cero (`C3`)
- **Rol oficial (Tabla 1):** Implementación desde cero.
- **Componentes / entregables que toca:** `C3` (implementación base y entornos).
- **Carpetas y archivos que toca:**
  - `src/__init__.py`
  - `src/modelo_propio.py`
  - `datos/__init__.py`
  - `datos/entornos.py`
  - `datos/README.md`
  - `informe/secciones/06_implementacion.tex`
- **Qué investiga y qué hace:**
  - Traduce Q-Learning tabular desde cero en `AgenteQLearning` usando **únicamente Python estándar y NumPy** (sin librerías externas de RL o ML).
  - Implementa la interfaz común: hiperparámetros en `__init__`, parámetro `random_state`, métodos `entrenar(entorno, episodios)` y `politica()`, registro de recompensas por episodio, atributos aprendidos terminados en `_` (`q_table_`, `politica_`, `recompensas_episodio_`) y `historial_` para el simulador.
  - Implementa el **reto adicional** del Grupo 3: cálculo de la política óptima mediante **iteración de valores** (*Value Iteration*) como referencia teórica.
  - Configura `Cuadricula3x3` y verifica los identificadores exactos offline en Gymnasium para `CliffWalking` (`v0` o `v1`), `FrozenLake-v1` (`is_slippery=True/False`) y `Taxi-v3`, documentándolos en `datos/README.md`.
- **Qué tiene que entregar al grupo:**
  - `src/modelo_propio.py` y `datos/entornos.py` 100 % propios, deterministas con `random_state`, ejecutables offline y documentados en `06_implementacion.tex` (con fragmentos clave de código).
  - El formato exacto de `historial_` acordado con **Persona 5**.
- **Qué debe poder explicar en la defensa:**
  - Cada línea de `AgenteQLearning` y `iteracion_de_valores`, por qué cumple `RESTRICCIONES.md` (sin delegar en librerías externas) y cómo hacer modificaciones en vivo (p. ej. cambiar decaimiento, desempate o métricas en `historial_`).
- **Conexiones:** recibe la especificación del ejemplo $3 \times 3$ y ecuaciones de **Persona 1**; entrega su código a **Persona 3** (para verificación en `tests/`), **Persona 4** (para experimentos), **Persona 5** (`historial_` para el simulador) y **Persona 6** (`06_implementacion.tex` y `demo.ipynb`).

---

### Persona 3 · Coordinación, metodología y verificación QA (`CRISP-ML(Q)`, `E2` y `C4`)
- **Roles oficiales (Tabla 1):** Coordinación y metodología **+** Verificación.
- **Componentes / entregables que toca:** Metodología CRISP-ML(Q), `E2` (Repositorio Git), `C4`.
- **Carpetas y archivos que toca:**
  - `docs/plan_trabajo_crisp_mlq.md`
  - `docs/guia_defensa.md`
  - `README.md`, `requirements.txt`, `.gitignore`
  - `tests/__init__.py`, `tests/test_ejemplo_a_mano.py`, `tests/test_modelo_propio.py`
  - `informe/secciones/05_metodologia.tex` y `informe/secciones/07_verificacion.tex`
- **Qué investiga y qué hace:**
  - **Como Coordinación y metodología:** organiza las fases de **CRISP-ML(Q)** aplicadas al estudio experimental; controla ramas y verifica que **las 6 personas tengan commits reales**; audita [`RESTRICCIONES.md`](./RESTRICCIONES.md) (offline, semillas fijadas, `< 2 minutos`, versiones exactas en `requirements.txt`); redacta `05_metodologia.tex` y prepara `docs/guia_defensa.md`.
  - **Como Verificación (`C4`):** construye pruebas con `pytest` para demostrar que `AgenteQLearning` **reproduce exactamente** el ejemplo resuelto a mano de `C2`, valida propiedades básicas (dimensiones de `q_table_`, actualización TD terminal/no terminal, explotación con $\varepsilon=0$, determinismo con `random_state`, contraste con iteración de valores) y formaliza el conteo de parámetros ($|\mathcal{S}| \times |\mathcal{A}|$: `36`, `64`, `192`, `3000`).
- **Qué tiene que entregar al grupo:**
  - Plan de trabajo CRISP-ML(Q), matriz de predicciones para la defensa y repositorio Git ordenado (`E2`) con commits de todos.
  - Suite `tests/` pasando al 100 % y secciones `05_metodologia.tex` y `07_verificacion.tex` con evidencia de las pruebas y tabla de conteo de parámetros.
- **Qué debe poder explicar en la defensa:**
  - Cómo se aplicó CRISP-ML(Q), cuántos parámetros aprende el modelo según el entorno y por qué las pruebas garantizan que la implementación coincide con la teoría.
- **Conexiones:** recibe el ejemplo a mano de **Persona 1** y el código de **Persona 2**; aprueba que el código pase `pytest` antes de que **Persona 4** y **Persona 5** cierren experimentos/simulador; entrega `05_metodologia.tex`, `07_verificacion.tex` y el registro de roles/aportes a **Persona 6**.

---

### Persona 4 · Experimentación y análisis (`C5`)
- **Rol oficial (Tabla 1):** Experimentación y análisis.
- **Componentes / entregables que toca:** `C5`.
- **Carpetas y archivos que toca:**
  - `notebooks/experimentos.ipynb`
  - `datos/resultados/`
  - `informe/figuras/` *(gráficas experimentales)*
  - `informe/tablas/` *(tablas estadísticas exportadas)*
  - `informe/secciones/08_experimentos_resultados.tex`
- **Qué investiga y qué hace:**
  - Diseña y ejecuta los **5 experimentos controlados mínimos** del Grupo 3 partiendo de una pregunta, cambiando **una sola variable a la vez**, repitiendo con **varias semillas** y reportando **media y desviación estándar**:
    1. Ruta aprendida en *Cliff Walking* frente a la ruta óptima (comparando contra `iteracion_de_valores`).
    2. Efecto individual de $\alpha$, $\gamma$ y $\varepsilon$.
    3. $\varepsilon$ fijo frente a $\varepsilon$ con decaimiento.
    4. Recompensa media por episodio con varias semillas (media $\pm$ desviación estándar).
    5. Entorno determinista frente a estocástico (*Frozen Lake* `is_slippery=False` vs. `is_slippery=True`).
  - Guarda CSVs en `datos/resultados/`, exporta figuras/tablas y redacta el análisis en `08_experimentos_resultados.tex`.
- **Qué tiene que entregar al grupo:**
  - Cuaderno `experimentos.ipynb` reproducible offline, gráficas y tablas con media $\pm$ DE y la sección `08_experimentos_resultados.tex` interpretada.
  - Hallazgos clave para alimentar Resumen, Discusión/Conclusiones y las diapositivas de la defensa.
- **Qué debe poder explicar en la defensa:**
  - Por qué cambió cada métrica al variar $\alpha$, $\gamma$, $\varepsilon$, decaimiento o deslizamiento, y predecir qué pasará antes de ejecutar un cambio en vivo.
- **Conexiones:** recibe código verificado de **Persona 2** y **Persona 3**; entrega insumos empíricos a **Persona 3** (para `guia_defensa.md`) y `08_experimentos_resultados.tex`, figuras y tablas a **Persona 6**.

---

### Persona 5 · Simulador interactivo (`C6` y `E4`)
- **Rol oficial (Tabla 1):** Simulador.
- **Componentes / entregables que toca:** `C6`, `E4`.
- **Carpetas y archivos que toca:**
  - `simulador/app.py`
  - `informe/figuras/` *(capturas de pantalla del simulador)*
  - `informe/secciones/09_simulador.tex`
- **Qué investiga y hace:**
  - Construye una aplicación interactiva en **Streamlit** o **Gradio** que muestre Q-Learning **paso a paso**, ejecutable offline con **un solo comando**.
  - Incluye controles para los hiperparámetros principales ($\alpha$, $\gamma$, $\varepsilon$, decaimiento, episodios, semilla y selector de entorno) y una cuadrícula que muestre: tabla $Q$ como **mapa de calor**, **flechas de la política** mejorando episodio a episodio y **animación del agente**.
  - Redacta `09_simulador.tex` describiendo su funcionamiento e incluyendo capturas representativas.
- **Qué tiene que entregar al grupo:**
  - `simulador/app.py` funcional con un solo comando (sin reimplementar lógica de Q-Learning), el comando exacto de arranque para documentarlo en `README.md`, capturas en `informe/figuras/` y `09_simulador.tex`.
- **Qué debe poder explicar en la defensa:**
  - Cómo el simulador consume `historial_` de `AgenteQLearning` sin tocar cálculos propios del algoritmo, qué representa el mapa de calor frente a las flechas y cómo modificar un control o vista en vivo.
- **Conexiones:** recibe `AgenteQLearning`, `historial_` y los entornos de **Persona 2** (validados por **Persona 3**); entrega el comando único a **Persona 3** (para `README.md`) y `09_simulador.tex` + capturas a **Persona 6**.

---

### Persona 6 · Documentación, informe LaTeX, presentación y demo (`E1`, `E3` y Demo)
- **Rol oficial (Tabla 1):** Documentación.
- **Componentes / entregables que toca:** `E1` (Informe LaTeX), `E3` (Presentación), cuaderno `demo.ipynb`.
- **Carpetas y archivos que toca:**
  - `informe/main.tex`, `informe/referencias.bib`, `informe/plantilla/`
  - `informe/secciones/01_resumen.tex`, `02_introduccion.tex`, `10_discusion_conclusiones.tex`, `11_anexo.tex`
  - `notebooks/demo.ipynb`
  - `presentacion/esquema_diapositivas.md` *(y archivo final de diapositivas `.pptx` / `.pdf`)*
- **Qué investiga y qué hace:**
  - Adapta la **plantilla oficial de LaTeX del aula virtual** (misma del primer trabajo grupal, corrigiendo la retroalimentación recibida) y aplica formato de citas **IEEE** en `referencias.bib`.
  - Ensambla las 12 secciones de la Tabla 2 en `informe/main.tex`; redacta Resumen, Introducción, Discusión/Conclusiones (uniendo teoría `C2` con resultados `C5`) y el Anexo (tabla de los 7 roles oficiales con el aporte de las 6 personas y enlace al repositorio).
  - Prepara `notebooks/demo.ipynb` para demostrar carga, conteo de parámetros, ejemplo a mano y entrenamiento en **menos de 2 minutos** offline, y arma la presentación (`E3`) de **máximo 15 diapositivas iniciando con C1**.
- **Qué tiene que demostrar como resultado:**
  - PDF final del informe (`E1`) compilado sin errores de formato ni referencias rotas.
  - Presentación (`E3`) de $\le 15$ diapositivas iniciando con `C1` en `presentacion/`.
  - `notebooks/demo.ipynb` probado cronometrando `< 2 minutos` offline.
- **Conexiones:** recibe de **Personas 1 a 5** sus secciones `.tex` (`03` a `09`), citas, figuras, tablas, capturas y código estable; entrega los entregables finales listos para subir y defender ante el docente.

---

## 3. Mapa de conexiones entre las 6 personas

```mermaid
flowchart TD
    P3["Persona 3: Coordinación + Verificación QA (CRISP-ML(Q), Git, C4)"] --> P1["Persona 1: Descripción y fundamento (C1 y C2)"]
    P3 --> P2["Persona 2: Implementación desde cero (C3 + Entornos)"]
    P1 -->|"Ecuaciones y ejemplo 3x3"| P2
    P1 -->|"Valores exactos del ejemplo a mano"| P3
    P2 -->|"AgenteQLearning + iteracion_de_valores"| P3
    P3 -->|"Suite pytest aprobada"| P4["Persona 4: Experimentación y análisis (C5)"]
    P3 -->|"Suite pytest aprobada"| P5["Persona 5: Simulador interactivo (C6 / E4)"]
    P2 -->|"historial_ y entornos"| P5
    P1 -->|"C1, C2 y citas"| P6["Persona 6: Documentación (E1 LaTeX, E3 Slides, Demo)"]
    P2 -->|"C3 y demo"| P6
    P3 -->|"Metodología, C4 y aportes"| P6
    P4 -->|"C5, figuras y tablas"| P6
    P5 -->|"C6 y capturas"| P6
```

### Puntos de integración obligatorios

| Conexión | Qué se entrega / acuerda | Archivos involucrados |
| --- | --- | --- |
| **P1 $\leftrightarrow$ P2 $\leftrightarrow$ P3** | Definición única de la cuadrícula $3\times 3$ (estados, acciones, recompensas, $\alpha$, $\gamma$, $\varepsilon$ y desempate) para que el cálculo manual coincida 100 % con el código y el test. | `04_fundamento_teorico.tex`, `datos/entornos.py`, `tests/test_ejemplo_a_mano.py` |
| **P2 $\leftrightarrow$ P5** | Formato exacto de `historial_` (lista de diccionarios por episodio con tabla $Q$, política, recompensa y trayectoria) para animar el simulador. | `src/modelo_propio.py`, `simulador/app.py` |
| **P3 $\rightarrow$ P4 y P5** | Luz verde de `pytest`: los experimentos finales y capturas del simulador solo se cierran cuando todas las pruebas de C4 pasan. | `tests/`, `notebooks/experimentos.ipynb`, `simulador/app.py` |
| **P1–P5 $\rightarrow$ P6** | Secciones `03`–`09`, entradas IEEE, figuras/tablas, capturas y comando único del simulador para compilar E1, E3 y `demo.ipynb`. | `informe/main.tex`, `informe/referencias.bib`, `presentacion/`, `README.md` |

---

## 4. Estructura completa del proyecto

```text
proyecto_fin_ciclo/
├── Guia_trabajo_grupal_fin_de_ciclo_2026_2s.pdf
├── CONTEXTO.md
├── RESTRICCIONES.md
├── README.md
├── requirements.txt
├── .gitignore
│
├── docs/                                  # [Persona 3: Coordinación]
│   ├── plan_trabajo_crisp_mlq.md
│   └── guia_defensa.md
│
├── src/                                   # [Persona 2: Implementación C3]
│   ├── __init__.py
│   └── modelo_propio.py
│
├── datos/                                 # [Persona 2: Entornos] + [Persona 4: Resultados]
│   ├── __init__.py
│   ├── README.md
│   ├── entornos.py
│   └── resultados/
│
├── tests/                                 # [Persona 3: Verificación C4]
│   ├── __init__.py
│   ├── test_ejemplo_a_mano.py
│   └── test_modelo_propio.py
│
├── notebooks/                             # [Persona 4: C5] + [Persona 6: Demo]
│   ├── experimentos.ipynb
│   └── demo.ipynb
│
├── simulador/                             # [Persona 5: Simulador C6 / E4]
│   └── app.py
│
├── presentacion/                          # [Persona 6: Presentación E3]
│   ├── .gitkeep
│   └── esquema_diapositivas.md
│
└── informe/                               # [Persona 6: Ensamblaje E1] + [Personas 1–5: Secciones]
    ├── main.tex
    ├── referencias.bib
    ├── plantilla/
    ├── figuras/
    ├── tablas/
    └── secciones/
        ├── 01_resumen.tex                 # [Persona 6]
        ├── 02_introduccion.tex            # [Persona 6]
        ├── 03_descripcion_usos.tex        # [Persona 1 - C1]
        ├── 04_fundamento_teorico.tex      # [Persona 1 - C2]
        ├── 05_metodologia.tex             # [Persona 3 - CRISP-ML(Q)]
        ├── 06_implementacion.tex          # [Persona 2 - C3]
        ├── 07_verificacion.tex            # [Persona 3 - C4]
        ├── 08_experimentos_resultados.tex # [Persona 4 - C5]
        ├── 09_simulador.tex               # [Persona 5 - C6]
        ├── 10_discusion_conclusiones.tex  # [Persona 6]
        └── 11_anexo.tex                   # [Persona 6 + aportes de las 6 personas]
```

---

## 5. Instalación y ejecución

> **Requisitos previos:** **Python 3.11 o superior** (`numpy==2.4.0` requiere Python $\ge 3.11$). Una vez instaladas las dependencias, toda la ejecución del proyecto funciona **100 % *offline***.

### 5.1 Instalación del entorno virtual (`.venv`)

En **Windows (PowerShell)**:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

En **Linux / macOS**:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

### 5.2 Pruebas unitarias y verificación (`C4`)

```powershell
# Ejecutar toda la suite de verificación (42 pruebas, incluye reproducción del ejemplo 3x3)
.\.venv\Scripts\python.exe -m pytest -v

# Verificar instanciación offline de los 5 entornos configurados y conteo de parámetros
.\.venv\Scripts\python.exe -c "from datos.entornos import verificar_entornos_offline; import pprint; pprint.pprint(verificar_entornos_offline())"
```

### 5.3 Cuadernos de experimentos y demostración (`C5` y Demo)

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebooks/
```

*(Cuadernos `notebooks/experimentos.ipynb` y `notebooks/demo.ipynb` en cierre por Persona 4 y Persona 6.)*

### 5.4 Comando único del simulador interactivo (`C6` / `E4`)

En **Windows (PowerShell)** desde la raíz del repositorio (con el entorno virtual `.venv`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run simulador/app.py
```

*(Alternativa directa: `.\.venv\Scripts\streamlit.exe run simulador/app.py`)*

En **Linux / macOS** desde la raíz del repositorio:

```bash
.venv/bin/python -m streamlit run simulador/app.py
```

*(Entregable `C6` / `E4` implementado y verificado 100 % offline por Persona 5 — Allison Jaramillo.)*

### 5.5 Generación del informe en LaTeX (`E1`)

*Pendiente de documentar el comando de compilación final desde `informe/main.tex` una vez cargada la plantilla oficial del aula virtual en `informe/plantilla/` por Persona 6.*
