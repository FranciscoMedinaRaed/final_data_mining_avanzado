# Data Mining Avanzado 2026 — Pipeline reutilizable de Machine Learning

Repositorio del trabajo práctico integrador de la materia **Data Mining Avanzado 2026** (Universidad Austral). Reúne las mini-prácticas de los **Ejercicios 1 a 9**, el módulo reutilizable [`src/toolkit.py`](src/toolkit.py) y el proyecto integrador del **Ejercicio 10** aplicado a dos datasets reales con variables heterogéneas y datos faltantes: **Adult Income** (clasificación) y **Ames House Prices** (regresión).

## Estructura del proyecto

```text
.
├── data/
│   └── Telco-Customer-Churn.csv                 # Dataset local de IBM para el Ej. 9
├── notebooks/
│   ├── 01_ej1_redes_neuronales.ipynb            # MLP y curvas de aprendizaje (Digits)
│   ├── 02_ej2_flights.ipynb                     # LSTM sobre serie temporal (flights)
│   ├── 03_ej3_svm.ipynb                         # SVM con kernels lineal, polinómico y RBF
│   ├── 04_ej4_slt_validacion.ipynb              # Validación cruzada y demo de data leakage
│   ├── 05_ej5_reduccion_dim.ipynb               # PCA, Kernel PCA y t-SNE (Digits)
│   ├── 06_ej6_clustering.ipynb                  # K-means y perfilado (Wholesale Customers)
│   ├── 07_ej7_ensambles.ipynb                   # Random Forest vs. Gradient Boosting (California Housing)
│   ├── 08_ej8_algoritmos_geneticos.ipynb        # Selección de variables con AG binario (DEAP)
│   ├── 09_ej9_supervivencia.ipynb               # Kaplan-Meier y Cox (Telco Customer Churn)
│   ├── 10a_ej10_adult_income.ipynb              # Pipeline integrador — Clasificación (Adult Income)
│   └── 10b_ej10_ames_house_prices.ipynb         # Pipeline integrador — Regresión (Ames House Prices)
├── reports/                                     # Gráficos, tablas CSV de resultados y entregables
├── src/
│   ├── __init__.py
│   └── toolkit.py                               # Funciones reutilizables del pipeline
├── .gitignore
├── .python-version                              # Versión de Python acordada por el equipo (3.12)
├── requirements.txt                             # Librerías y versiones fijadas
└── README.md
```

## Integrantes y distribución del trabajo

| Integrante | Ejercicios liderados | Funciones en `src/toolkit.py` | Notebooks |
| --- | --- | --- | --- |
| **Integrante 1**: Carvallo, Gustavo | Ej. 4, Ej. 7 y Ej. 10 (Ames House Prices) | `evaluate_model()`, `explain_model()` | `04_ej4_slt_validacion.ipynb`, `07_ej7_ensambles.ipynb`, `10b_ej10_ames_house_prices.ipynb` |
| **Integrante 2**: Medina Raed, Francisco | Ej. 1, Ej. 2 y Ej. 10 (Adult Income) | `plot_learning_curves()` | `01_ej1_redes_neuronales.ipynb`, `02_ej2_flights.ipynb`, `10a_ej10_adult_income.ipynb` |
| **Integrante 3**: Carraud, Ignacio | Ej. 3, Ej. 5 y Ej. 6 | `explore_2d()`, `profile_clusters()` | `03_ej3_svm.ipynb`, `05_ej5_reduccion_dim.ipynb`, `06_ej6_clustering.ipynb` |
| **Integrante 4**: García Ferrari, Karen Micaela | Ej. 8, Ej. 9, tabla conjunta Ej. 10, reflexión final y cierre PDF | *(reutiliza `evaluate_model()`)* | `08_ej8_algoritmos_geneticos.ipynb`, `09_ej9_supervivencia.ipynb` |

## Módulo reutilizable (`src/toolkit.py`)

Todas las funciones trabajan con semilla fija (`DEFAULT_RANDOM_STATE = 42`) y admiten estimadores o `Pipeline` de `scikit-learn`:

- `plot_learning_curves(model, X, y, cv=5, scoring=None, random_state=42)` → grafica curvas de aprendizaje (entrenamiento vs. validación) y devuelve la `Figure`.
- `evaluate_model(model, X, y, metrics=None, k=5, random_state=42)` → ejecuta validación cruzada (`StratifiedKFold` en clasificación, `KFold` en regresión) y devuelve un `DataFrame` con media y desvío por métrica.
- `explore_2d(X, labels=None, random_state=42)` → proyecta a 2D con PCA, Kernel PCA (RBF) y t-SNE en tres gráficos comparativos y devuelve `(fig, info)`.
- `profile_clusters(X, labels, X_scaled=None)` → devuelve un diccionario con perfiles promedio por cluster (`summary`), desvíos porcentuales respecto al promedio general (`pct_diff`) y silueta global (`silhouette`).
- `explain_model(model, X_test, y_test, scoring=None, n_repeats=10, random_state=42, top_n=None, title=None)` → calcula importancia por permutación sobre datos de prueba y devuelve `(fig, importances_df)`.

## Instalación

El proyecto utiliza **Python 3.12** (fijado en `.python-version`).

1. Clonar el repositorio y crear el entorno virtual:

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate

# Alternativa con uv (lee automáticamente .python-version):
# uv venv .venv && source .venv/bin/activate
```

2. Instalar las dependencias fijadas:

```bash
pip install -r requirements.txt
# O con uv: uv pip install -r requirements.txt
```

## Ejecución de los notebooks

Lanzar Jupyter desde la **raíz del repositorio**:

```bash
jupyter notebook
```

Todos los notebooks que utilizan `src/toolkit.py` incluyen al inicio un bloque estándar para asegurar la importación sin errores de ruta, tanto si Jupyter se abre desde la raíz como desde `notebooks/`:

```python
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.toolkit import evaluate_model, explain_model, plot_learning_curves
```

## Cómo ejecutar el pipeline sobre un dataset nuevo

Para reutilizar el flujo completo del Ejercicio 10 sobre cualquier dataset tabular nuevo (clasificación o regresión), seguir estos pasos:

1. **Cargar los datos** en `data/` (o desde OpenML/CSV), separar las variables predictoras `X` y la variable objetivo `y`, y descartar columnas identificadoras (como `Id`).
2. **Detectar columnas numéricas y categóricas** y reservar un conjunto de prueba (`X_test`, `y_test`) antes de ajustar cualquier transformación:

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.toolkit import (
    DEFAULT_RANDOM_STATE,
    evaluate_model,
    explain_model,
    plot_learning_curves,
)

# 1) Cargar dataset nuevo
df = pd.read_csv("data/mi_dataset.csv")
X = df.drop(columns=["target"])
y = df["target"]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# 2) Reservar conjunto de prueba antes de preprocesar (evita data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=DEFAULT_RANDOM_STATE
)
```

3. **Encapsular el preprocesamiento y el modelo en un `Pipeline`** (si el problema es de regresión con target muy asimétrico, envolver el `Pipeline` con `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` como en `10b_ej10_ames_house_prices.ipynb`):

```python
preproceso = ColumnTransformer([
    ("num", Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("codificar", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

modelo = Pipeline([
    ("preproceso", preproceso),
    ("modelo", GradientBoostingClassifier(random_state=DEFAULT_RANDOM_STATE)),
])
```

4. **Optimizar, validar e interpretar con `src/toolkit.py`**:

```python
# Validación cruzada (detecta automáticamente clasificación o regresión)
resultados_cv = evaluate_model(modelo, X_train, y_train, k=5)
print(resultados_cv)

# Ajuste final e interpretación sobre datos no vistos
modelo.fit(X_train, y_train)
fig_imp, tabla_imp = explain_model(modelo, X_test, y_test, top_n=15)
fig_lc = plot_learning_curves(modelo, X_train, y_train, cv=5)
```

5. **Exportar resultados**: guardar tablas comparativas (`.csv`) y gráficos (`.png`) en `reports/`.

## Reproducibilidad

- Todos los procesos aleatorios (particiones, k-fold, modelos, permutaciones, algoritmos evolutivos y LSTM) utilizan semilla fija (`random_state=42` / `DEFAULT_RANDOM_STATE`).
- Todos los preprocesamientos (imputación, escalado, codificación y selección de variables) se ejecutan dentro de objetos `Pipeline` y `ColumnTransformer` para evitar *data leakage*.
