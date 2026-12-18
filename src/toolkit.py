"""Funciones reutilizables del pipeline de Machine Learning.

Cada integrante debe implementar las funciones correspondientes a sus ejercicios.

Importante: 
- Respetar el contrato de la funcion, es decir respetar los argumentos
que recibe, el tipo de estos, al igual que el tipo de retorno (lo que devuelve), ya
que estas funciones seran reutilizadas en varios lugares.
- No modifique funciones ya implementadas por otro integrante
- Documente su codigo con docstrings, la documentacion inicial es una referencia, modifiquela 
si lo considera necesario, sin romper el contrato de la funcion.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, learning_curve

from time import perf_counter

from sklearn.decomposition import KernelPCA, PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array

DEFAULT_RANDOM_STATE = 42

# Diccionario de metricas, mapea el nombre corto de una metrica al nombre 
# interno que usa scikit-learn, ej: "rmse" -> "neg_root_mean_squared_error"
_SCORING_ALIASES = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "auc": "roc_auc",
}


def plot_learning_curves(
    model,
    X,
    y,
    cv=5,
    scoring=None,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Grafica curvas de aprendizaje (train y validacion) para un modelo.

    Usa `sklearn.model_selection.learning_curve` para evaluar como evoluciona
    el desempeno a medida que crece el tamano del conjunto de entrenamiento.
    Para cada tamano (8 tamanos, del 10% al 100% del train de cada fold) entrena
    el modelo desde cero y mide el desempeno sobre los datos con los que entreno
    (train) y sobre el fold de validacion. Sirve para diagnosticar:
    - Subajuste: las dos curvas bajas y cerca una de la otra.
    - Sobreajuste: train mucho mejor que validacion (brecha grande).
    Responsable: Integrante 2 (Ej. 1 y Ej. 10).

    Parametros
    ----------
    model : estimator o Pipeline
        Modelo compatible con scikit-learn (puede incluir preprocesamiento).
    X : array-like o pandas.DataFrame
        Matriz de variables predictoras.
    y : array-like o pandas.Series
        Variable objetivo (clasificacion o regresion).
    cv : int o CV splitter, opcional
        Cantidad de folds o esquema de validacion cruzada (default: 5). Si es un
        entero se usa StratifiedKFold (clasificacion) o KFold (regresion), mezclados.
    scoring : str o callable, opcional
        Metrica de scikit-learn a graficar; si es None usa el score por defecto
        del estimador (accuracy en clasificacion, R2 en regresion). Acepta los
        alias "rmse", "mae", "mse" y "auc". Las metricas de error ("neg_...")
        se grafican en positivo (mas bajo = mejor).
    random_state : int, opcional
        Semilla para reproducibilidad al particionar los datos (default: 42).

    Devuelve
    --------
    matplotlib.figure.Figure
        Figura con las curvas de entrenamiento y validacion. Las medias graficadas
        se pueden recuperar de las lineas del eje:
        `fig.axes[0].lines[0]` (train) y `fig.axes[0].lines[1]` (validacion),
        con `.get_xdata()` (tamanos) y `.get_ydata()` (scores).
    """
    # Igual que en evaluate_model: si cv es un entero, armamos los folds segun el tipo
    # de modelo. En clasificacion estratificamos para que cada fold tenga la misma
    # proporcion de clases; en regresion no hay clases, asi que KFold comun.
    if isinstance(cv, int):
        if is_classifier(model):
            cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        elif is_regressor(model):
            cv = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        else:
            raise ValueError(
                "El modelo dado no es un clasificador ni un regresor de scikit-learn."
            )

    # Normalizamos los alias del proyecto (ej: "rmse" -> "neg_root_mean_squared_error")
    if isinstance(scoring, str):
        scoring = _SCORING_ALIASES.get(scoring, scoring)

    # learning_curve devuelve matrices (n_tamanos x n_folds) con el score de cada
    # entrenamiento. shuffle=True hace que los subconjuntos chicos se elijan al azar
    # y no sean "las primeras n filas" (si los datos vienen ordenados, eso falla).
    sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=cv,
        train_sizes=np.linspace(0.1, 1.0, 8),
        scoring=scoring,
        shuffle=True,
        random_state=random_state,
        n_jobs=-1,
    )

    # Nombre de la metrica para el eje Y. scikit-learn devuelve los errores en negativo
    # ("mas alto = mejor"), asi que les invertimos el signo para leerlos como error.
    es_error = isinstance(scoring, str) and scoring.startswith("neg_")
    if scoring is None:
        etiqueta = "Accuracy" if is_classifier(model) else "R2"
    elif es_error:
        train_scores, val_scores = -train_scores, -val_scores
        etiqueta = scoring[4:].replace("_", " ").capitalize()
    else:
        etiqueta = str(scoring).replace("_", " ").capitalize()

    # Cada punto de la curva es el promedio de los folds; la banda es +/- 1 desvio
    # entre folds (muestra que tan estable es el resultado).
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sizes, train_mean, "o-", color="#1f77b4", label="Entrenamiento")
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                    color="#1f77b4", alpha=0.15)
    ax.plot(sizes, val_mean, "o-", color="#d62728", label="Validacion (CV)")
    ax.fill_between(sizes, val_mean - val_std, val_mean + val_std,
                    color="#d62728", alpha=0.15)

    # Si el modelo es un Pipeline, el titulo usa el nombre del ultimo paso (el modelo).
    nombre = type(model[-1] if hasattr(model, "steps") else model).__name__
    ax.set_title(f"Curva de aprendizaje: {nombre}")
    ax.set_xlabel("Cantidad de ejemplos de entrenamiento")
    ax.set_ylabel(etiqueta)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right" if es_error else "lower right")
    fig.tight_layout()

    return fig


def evaluate_model(
    model,
    X,
    y,
    metrics=None,
    k=5,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Evalua un modelo con k-fold cross-validation devolviendo la media y el
    desvio para cada metrica.

    Soporta tanto modelos de clasificacion (predecir una etiqueta o categoria) 
    como modelos de regresion (predecir un numero continuo). Las metricas por
    defecto segun el tipo de modelo son:
    - Clasificacion: accuracy, f1 y roc_auc (metricas de cuantos aciertos)
    - Regresion: rmse, mae y r2 (metricas de que tan lejos estan los valores predichos)

    Responsable: Integrante 1 (Ej. 4).

    Parametros
    ----------
    model : estimator o Pipeline
        Estimador o Pipeline de scikit-learn a evaluar.
    X : array-like o pandas.DataFrame
        Variables predictoras.
    y : array-like o pandas.Series
        Variable objetivo.
    metrics : list[str] o dict, opcional
        Metricas a calcular. Si es None, selecciona un conjunto default
        segun el tipo de modelo.
    k : int, opcional
        Numero de folds para validacion cruzada (default: 5).
    random_state : int, opcional
        Semilla a usar para las particiones de CV (default: 42).

    Devuelve
    --------
    pandas.DataFrame
        Tabla con el nombre de cada metrica y su media y desviacion estandar.
        Nota: las metricas de error como RMSE y MAE se devuelven en positivo.
        Ejemplo: `resultados.loc["accuracy", "mean"]`.
    """

    # Verifica si el modelo dado es un clasificador (predice etiqueta) o un regresor (predice un numero).
    if is_classifier(model):
        # En el caso que sea un clasificador, se estratifica, es decir que 
        # se conserva la proporcion de clases (o etiquetas) en cada una de las particiones.
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)

        # Se define el scoring por defecto segun si es binaria o no.
        # Tanto f1 como roc_auc estan pensadas para casos binarios (una sola clase positiva).
        # En caso de tener mas de 2 clases, se usa:
        # - f1_weighted: f1 por cada clase y luego lo promedia ponderandolo por clase. 
        # - roc_auc_ovr: AUC de cada clase contra todas las demas (one vs rest) y luego los promedia.
        is_binary = len(np.unique(y)) == 2
        default_scoring = (
            {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}
            if is_binary
            else {
                "accuracy": "accuracy",
                "f1_weighted": "f1_weighted",
                "roc_auc_ovr": "roc_auc_ovr",
            }
        )
    elif is_regressor(model):
        # En caso que sea un regresor no tenemos que estratificar, directamente
        # hacemos KFold con mezcla (shuffle)
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)

        # Se define el scoring por defecto para regresion
        default_scoring = {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        }
    else:
        # Si el modelo no es un clasificador ni un regresor, tiramos un error.
        raise ValueError(
            "El modelo dado no es un clasificador ni un regresor de scikit-learn."
        )

    # Normalizamos `metrics` siempre a un diccionario {nombre_visible: scorer_sklearn}
    if metrics is None:
        # Si no se le pasa metrics a la funcion, usamos las metricas por default
        scoring = default_scoring
    elif isinstance(metrics, dict):
        # Si se le pasa metrics lo usamos. Como es un diccionario respetamos los nombres
        # elegidos por el usuario.
        # Tambien se normaliza el nombre de la metrica, si esta definida en _SCORING_ALIASES,
        # de lo contrario usa el mismo nombre dado.
        scoring = {
            name: _SCORING_ALIASES.get(scorer, scorer)
            for name, scorer in metrics.items()
        }
    else:
        # Si se le pasa metrics como una lista o string, lo convertimos a un diccionario.
        metric_list = [metrics] if isinstance(metrics, str) else list(metrics)
        scoring = {}
        for m in metric_list:
            # De igual manera normaliza el nombre de la metrica
            scorer = _SCORING_ALIASES.get(m, m)
            # En el caso que el usuario pase el nombre de la metrica en negativo 
            # (ejemplo neg_root_mean_squared_error), le sacamos el prefijo "neg_" 
            # porque al final le invertimos el signo.
            display_name = m[4:] if isinstance(m, str) and m.startswith("neg_") else m
            scoring[display_name] = scorer

    # Usamos la funcion cross_validate para evaluar el modelo con cross validation 
    # segun las metricas dadas en scoring y devolvemos los resultados.
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False, # No nos interesa los scores de entrenamiento
    )

    rows = []
    # Iteramos cada item de las metricas (scoring) y por cada una de ellas devolvemos 
    # la media y el desvio estandar.
    for name, scorer in scoring.items():
        # cross_validate devuelve un diccionario donde cada clave (segun el nombre del scoring dado) 
        # tiene un array con los K (cantidad de folds) resultados. 
        fold_scores = cv_results[f"test_{name}"]
        # Como scikit-learn devuelve metricas de error en negativo ("mas alto = mejor"),
        # le invertimos el signo para devolver errores positivos.
        if isinstance(scorer, str) and scorer.startswith("neg_"):
            fold_scores = -fold_scores

        # Finalmente le calculamos la media y el desvio estandar a los resultados de cada fold.
        rows.append(
            {
                "metric": name,
                "mean": float(np.mean(fold_scores)),
                "std": float(np.std(fold_scores)),
            }
        )

    # Convertimos el resultado en un dataframe de pandas y lo devolvemos, lo indexamos
    # por el nombre de la metrica para facilitar la lectura de la tabla.
    return pd.DataFrame(rows).set_index("metric")


def explore_2d(X, labels=None, random_state=DEFAULT_RANDOM_STATE):
    """Recibe datos numéricos y etiquetas opcionales; devuelve una figura e info.

    Proyecta las mismas observaciones con PCA, Kernel PCA RBF y t-SNE.
    Muestra tres gráficos juntos y usa las etiquetas sólo para colorear y
    describir los resultados, nunca para ajustar las proyecciones.

    X debe tener al menos cinco filas y dos columnas, sin valores faltantes.
    Se acepta una matriz o un DataFrame; no se modifica el argumento.
    El preprocesamiento se realiza antes de llamar a esta función: por ejemplo,
    en Digits se usan los píxeles divididos por 16, sin estandarizar cada columna.

    Conserva la configuración del ejercicio 5: gamma RBF=0.1, perplejidad=30,
    1000 iteraciones e inicialización PCA. En conjuntos pequeños se reducen
    la perplejidad y los vecinos de las métricas para respetar sus límites.

    Devuelve (fig, info). info incluye las proyecciones pca, kpca y tsne,
    pca_explained_variance_ratio y, como complemento, modelos, métricas,
    coordenadas y configuración. Las métricas describen la proyección del
    conjunto recibido; no estiman el acierto de un clasificador con datos nuevos.
    """
    # Se trabaja con una copia numérica, conservando todas las observaciones.
    datos = check_array(
        X, dtype=np.float64, ensure_min_samples=5,
        ensure_min_features=2, copy=True
    )
    n, p = datos.shape
    if np.all(np.ptp(datos, axis=0) == 0):
        raise ValueError("X no presenta variación entre observaciones.")

    etiquetas = None
    if labels is not None:
        if (
            isinstance(X, pd.DataFrame)
            and isinstance(labels, pd.Series)
            and not labels.index.equals(X.index)
        ):
            raise ValueError("El índice de labels debe coincidir con el de X.")
        etiquetas = np.asarray(labels)
        if etiquetas.ndim != 1 or len(etiquetas) != n:
            raise ValueError("Se necesita una etiqueta por observación, en el mismo orden.")
        if pd.isna(etiquetas).any():
            raise ValueError("labels no puede contener etiquetas faltantes.")

    gamma = 0.1
    perplejidad = min(30.0, float(n - 1))
    vecinos_metricas = min(10, (n - 1) // 2)
    modelos = {
        "PCA": PCA(n_components=2, svd_solver="full"),
        "Kernel PCA (RBF)": KernelPCA(
            n_components=2, kernel="rbf", gamma=gamma,
            eigen_solver="arpack", random_state=random_state
        ),
        "t-SNE": TSNE(
            n_components=2, perplexity=perplejidad, learning_rate="auto",
            max_iter=1000, init="pca", random_state=random_state,
            method="barnes_hut", angle=0.5
        ),
    }

    coordenadas, registros = {}, []
    for nombre, modelo in modelos.items():
        # Las etiquetas no intervienen en ninguno de los tres ajustes.
        comienzo = perf_counter()
        Z = modelo.fit_transform(datos)
        segundos = perf_counter() - comienzo
        coordenadas[nombre] = Z
        fila = {
            "Método": nombre,
            "Ajuste (s)": segundos,
            "Trustworthiness": float(trustworthiness(
                datos, Z, n_neighbors=vecinos_metricas, metric="euclidean"
            )),
        }
        if etiquetas is not None:
            # Al omitir X en kneighbors se excluye la propia observación.
            vecinos = NearestNeighbors(n_neighbors=vecinos_metricas).fit(Z)
            indices = vecinos.kneighbors(return_distance=False)
            fila["Vecinos misma clase (%)"] = 100 * float(
                np.mean(etiquetas[indices] == etiquetas[:, None])
            )
        registros.append(fila)

    varianza = modelos["PCA"].explained_variance_ratio_.copy()
    titulos = {
        "PCA": f"PCA | varianza en 2D: {100 * varianza.sum():.2f}%",
        "Kernel PCA (RBF)": f"Kernel PCA RBF | gamma={gamma:g}",
        "t-SNE": f"t-SNE | perplejidad={perplejidad:g}",
    }

    # Los colores mantienen la misma correspondencia en los tres gráficos.
    if etiquetas is not None:
        codigos, niveles = pd.factorize(etiquetas, sort=False)
        cmap = plt.get_cmap(
            "tab10" if len(niveles) <= 10 else "tab20", len(niveles)
        )

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (nombre, Z) in zip(axes, coordenadas.items()):
        if etiquetas is None:
            ax.scatter(Z[:, 0], Z[:, 1], s=10, alpha=0.65, color="#1E2761")
        else:
            for indice, nivel in enumerate(niveles):
                mascara = codigos == indice
                ax.scatter(
                    Z[mascara, 0], Z[mascara, 1], s=10, alpha=0.65,
                    color=cmap(indice), label=str(nivel), linewidths=0
                )
        ax.set(title=titulos[nombre], xlabel="Coordenada 1", ylabel="Coordenada 2")

    axes[0].set(xlabel="Componente principal 1", ylabel="Componente principal 2")
    if etiquetas is not None:
        handles, nombres = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, nombres, loc="lower center", ncol=min(10, len(nombres)),
            title="Etiqueta (usada sólo para colorear)", frameon=False
        )
    fig.suptitle("Mismas observaciones y mismo preprocesamiento")
    fig.tight_layout(rect=(0, 0.13 if etiquetas is not None else 0, 1, 0.94))
    plt.show()

    info = {
        "pca": coordenadas["PCA"],
        "kpca": coordenadas["Kernel PCA (RBF)"],
        "tsne": coordenadas["t-SNE"],
        "pca_explained_variance_ratio": varianza,
        "embeddings": coordenadas,
        "models": modelos,
        "scaler": None,
        "X_prepared": datos,
        "metrics": pd.DataFrame(registros).set_index("Método"),
        "pca_variance_ratio": varianza,
        "figure": fig,
        "axes": axes,
        "parameters": {
            "n_samples": n, "n_features": p, "standardize": False,
            "gamma_rbf": gamma, "perplexity": perplejidad,
            "random_state": int(random_state), "max_iter": 1000,
            "n_neighbors_metrics": vecinos_metricas,
        },
    }
    return fig, info


def profile_clusters(X, labels, X_scaled=None):
    """Recibe datos originales y grupos; devuelve perfil, porcentajes y silueta.

    X es una tabla numérica sin escalar, con una fila por observación. Admite
    valores negativos, pero no faltantes ni infinitos. No modifica los datos
    ni vuelve a agruparlos. labels contiene una etiqueta por fila en el mismo
    orden; si es una Series, su índice debe coincidir con el de X.

    X_scaled permite pasar el espacio utilizado para construir los grupos.
    Si se omite, la silueta se calcula sobre X original, según el contrato
    del proyecto. En Wholesale debe pasarse X_scaled=Z_final para usar las
    distancias después de log1p y estandarización. Esta función no aplica
    transformaciones logarítmicas ni ajusta un escalador.

    Devuelve un diccionario con:
    - summary: cantidad, porcentaje de observaciones y medias por grupo.
    - pct_diff: 100 * (media del grupo / media general - 1).
    - silhouette: silueta global, o NaN si no está definida para la partición.

    Una media general igual a cero deja su porcentaje como NaN. Si la media
    general es negativa, el porcentaje debe interpretarse con esa referencia.
    El ruido identificado con -1 debe analizarse por separado.
    """
    # Se conservan las unidades originales para describir los perfiles.
    tabla = (
        X.copy(deep=True)
        if isinstance(X, pd.DataFrame)
        else pd.DataFrame(X).copy()
    )
    if tabla.empty or not tabla.columns.is_unique:
        raise ValueError("Se necesitan filas y columnas con nombres únicos.")
    tabla = tabla.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(tabla.to_numpy()).all():
        raise ValueError("Los valores deben ser numéricos, finitos y sin faltantes.")
    if {"n_clientes", "%_clientes"} & set(tabla.columns):
        raise ValueError("Esos nombres de columna están reservados para el perfil.")

    if isinstance(labels, pd.Series) and not labels.index.equals(tabla.index):
        raise ValueError("El índice de labels debe coincidir exactamente con el de X.")
    etiquetas = np.asarray(labels)
    if (
        etiquetas.ndim != 1
        or len(etiquetas) != len(tabla)
        or pd.isna(etiquetas).any()
    ):
        raise ValueError("Se necesita una etiqueta no faltante por fila, en el mismo orden.")
    if -1 in pd.unique(etiquetas):
        raise ValueError("La etiqueta -1 representa ruido; analizarlo por separado.")

    grupos = pd.Series(etiquetas, index=tabla.index, name="Grupo")
    medias = tabla.groupby(grupos, sort=True).mean()
    cantidades = grupos.value_counts().reindex(medias.index).astype(int)
    perfil = pd.concat([
        cantidades.rename("n_clientes"),
        (100 * cantidades / len(tabla)).rename("%_clientes"),
        medias,
    ], axis=1)

    # Cada grupo se compara con el promedio de todas las observaciones.
    promedio_global = tabla.mean().replace(0, np.nan)
    desvios_pct = (medias.div(promedio_global, axis="columns") - 1.0) * 100

    if X_scaled is None:
        espacio = tabla.to_numpy(copy=True)
    else:
        if (
            isinstance(X_scaled, pd.DataFrame)
            and not X_scaled.index.equals(tabla.index)
        ):
            raise ValueError("X_scaled debe conservar el índice y orden de X.")
        espacio = check_array(X_scaled, dtype=float)
        if espacio.shape[0] != len(tabla):
            raise ValueError("X_scaled debe tener una fila por observación de X.")

    # La silueta requiere entre dos y n-1 grupos.
    k = len(medias)
    silueta = (
        float(silhouette_score(espacio, etiquetas))
        if 2 <= k < len(tabla) else float("nan")
    )
    return {"summary": perfil, "pct_diff": desvios_pct, "silhouette": silueta}


def explain_model(
    model,
    X_test,
    y_test,
    scoring=None,
    n_repeats=10,
    random_state=DEFAULT_RANDOM_STATE,
    top_n=None,
    title=None,
):
    """Calcula la importancia de cada variable por permutacion y genera un grafico de barras ordenado.

    Se mezclan al azar los valores de cada variable (columna) por separado, esto rompe la relacion
    entre esa variable y el target (valor a predecir), luego evalua cuanto empeoro el desempeño del 
    modelo, si empeoro mucho significa que esa variable era importante para el modelo.

    Responsable: Integrante 1 (Ej. 7 y Ej. 10).

    Parametros
    ----------
    model : estimator o Pipeline
        Estimador o Pipeline de scikit-learn.
    X_test : array-like o pandas.DataFrame
        Variables predictoras del conjunto de prueba.
    y_test : array-like o pandas.Series
        Variable objetivo del conjunto de prueba.
    scoring : str, opcional
        Metrica a usar para medir la caida del desempeño. Por default
        usa `R2` si el modelo es de regresion o `accuracy` si es de clasificacion.
        Acepta alias como "rmse", "mae" y "auc".
    n_repeats : int, opcional
        Cantidad de permutaciones aleatorias que hace por variable (default: 10)
    random_state : int, opcional
        Semilla a usar para las permutaciones (default: 42).
    top_n : int, opcional
        Cantidad maxima de variables a graficar, por default grafica todas.
        La tabla devuelta siempre tiene todas las variables.
    title : str, opcional
        Titulo para el grafico.

    Devuelve
    --------
    tuple[matplotlib.figure.Figure, pandas.DataFrame]
        - `fig`: grafico de barras horizontales ordenado de mayor a menor importancia de variables.
        - `importances_df`: tabla ordenada de mayor a menor, con el nombre de la variable ("feature"),
            la media ("importance_mean") y el desvio estandar ("importance_std") de la importancia de la variable. 
          `["feature", "importance_mean", "importance_std"]`.
    """

    # Calculamos la metrica que se usara para medir la caida del desempeño.
    if scoring is None:
        # Clasificador, predice una etiqueta, scoring por default: "accuracy"
        if is_classifier(model):
            resolved_scoring = "accuracy"
        # Regresor, predice un numero, scoring por default: "r2"
        elif is_regressor(model):
            resolved_scoring = "r2"
        # Si el modelo no es un clasificador ni un regresor, tiramos un error.
        else:
            raise ValueError(
                "El modelo dado no es un clasificador ni un regresor de scikit-learn."
            )
    else:
        # Se normaliza el nombre de la metrica si esta definida en _SCORING_ALIASES, si no, se usa el nombre original
        resolved_scoring = _SCORING_ALIASES.get(scoring, scoring) if isinstance(scoring, str) else scoring

    # Aca simplemente buscamos los nombres de las columnas para que la tabla y el grafico sean mas legibles.
    if hasattr(X_test, "columns"):
        # Si X_test es un dataframe de Pandas usamos directamente el nombre de sus columnas.
        feature_names = list(X_test.columns)
    elif hasattr(model, "feature_names_in_"):
        # Si X_test no es un dataframe de Pandas, buscamos los nombres de las columnas en el propio modelo.
        feature_names = list(model.feature_names_in_)
    else:
        # Caso contrario, asignamos nombres genericos del tipo `feature_{i}`
        feature_names = [f"feature_{i}" for i in range(np.asarray(X_test).shape[1])]

    # Usamos la funcion permutation_importance para calcular la importancia de cada variable
    # por permutacion.
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=resolved_scoring,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    # Construimos el dataframe de variables ordenado por importancia promedio descendente, 
    # de mayor a menor importancia.
    importances_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": perm.importances_mean, # Importancia media 
                "importance_std": perm.importances_std, # Desvio estandar de la importancia
            }
        )
        .sort_values("importance_mean", ascending=False) # Lo ordenamos
        .reset_index(drop=True) # Como ordenamos las filas, tambien le pedimos que resete los indices con el nuevo orden
    )

    # Si el usuario paso el parametro top_n, solamente tomamos las primeras n filas para el grafico
    plot_df = importances_df.head(top_n) if top_n is not None else importances_df

    # `barh` dibuja desde abajo hacia arriba, es decir la variable mas importante estaria abajo,
    # por ello invertimos el orden para que dibuje la variable mas importante arriba.
    plot_df = plot_df.iloc[::-1]

    # Calculamos de forma automatica el alto del grafico segun la cantidad de variables a graficar.
    # Minimo 4 y sumamos 0.45 por cada variable y agregamos un 1.5 mas para el titulo.
    fig_height = max(4.0, 0.45 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(8.0, fig_height))

    # Graficamos las barras horizontales usando ax.barh
    ax.barh(
        plot_df["feature"], # eje y
        plot_df["importance_mean"], # eje x
        xerr=plot_df["importance_std"], # desvio estandar como una linea horizontal (mas menos 1 desvio)
        capsize=3, # rayas verticales en los extremos de la linea del desvio estandar
        color="#2b6cb0", # azul
        alpha=0.9, # transparencia
    )

    # Graficamos una linea de referencia en 0, todos los valores cercanos
    # o menores a el, indican que al permutar esas variables el modelo NO
    # empeoro su desempeño.
    ax.axvline(
        0.0, # en 0
        color="#4a5568", # gris 
        linestyle="--", 
        linewidth=1.0
    )

    # Setea los labels de los ejes y el titulo del grafico.
    metric_label = scoring if isinstance(scoring, str) else resolved_scoring
    ax.set_xlabel(f"Caida media del desempeno al permutar ({metric_label})")
    ax.set_ylabel("Variable")
    ax.set_title(title or "Importancia de variables por permutacion")

    ax.grid(axis="x", linestyle="--", alpha=0.35) # agrega lineas verticales de referencia
    fig.tight_layout() # ajusta automaticamente los margenes para que nada haga overlap o quede cortado

    # Devuelve el grafico y la tabla ordenada.
    return fig, importances_df

# =============================================================================
# Extensión Ej. 10 (Adult Income): rama de Deep Learning
# Dos clasificadores binarios en TensorFlow/Keras con la interfaz de scikit-learn
# (fit / predict / predict_proba), para que entren en el mismo pipeline que el
# resto de los modelos: evaluate_model(), explain_model(), clone(), Pipeline.
# TensorFlow se importa solo cuando se entrena, así los demás notebooks no lo
# necesitan cargado.
# =============================================================================

from sklearn.base import BaseEstimator, ClassifierMixin

def _entrenar_keras_binario(modelo, entradas, y, *, learning_rate, weight_decay,
                            batch_size, max_epochs, patience, validation_fraction,
                            random_state, verbose):
    """Compila y entrena un modelo Keras de salida sigmoide con AdamW y early stopping
    sobre el AUC de una porción estratificada del entrenamiento. Comparte el
    procedimiento de entrenamiento entre las dos clases de abajo, para que la
    comparación entre ellas dependa solo de la arquitectura.

    `entradas` es un array o una lista de arrays (una por input del modelo).
    Devuelve el historial de entrenamiento (dict) y la cantidad de épocas usadas."""
    from sklearn.model_selection import train_test_split
    from tensorflow import keras

    lista = entradas if isinstance(entradas, list) else [entradas]
    idx = np.arange(len(y))
    i_tr, i_val = train_test_split(idx, test_size=validation_fraction,
                                   stratify=y, random_state=random_state)
    tr = [a[i_tr] for a in lista]
    val = [a[i_val] for a in lista]
    if not isinstance(entradas, list):
        tr, val = tr[0], val[0]

    modelo.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    parada = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience,
                                           restore_best_weights=True)
    hist = modelo.fit(tr, y[i_tr], validation_data=(val, y[i_val]), epochs=max_epochs,
                      batch_size=batch_size, callbacks=[parada], verbose=verbose)
    return hist.history, len(hist.history["loss"])


class MLPKerasClassifier(ClassifierMixin, BaseEstimator):
    """MLP para clasificación binaria en Keras, con la interfaz de scikit-learn.

    Recibe una matriz numérica ya preprocesada (va al final de un Pipeline, después de
    `build_preprocessor`: imputación + escalado + one-hot). Se entrena exactamente igual
    que `FTTransformerClassifier` (AdamW, mismo lote, mismo early stopping), para que la
    comparación entre los dos dependa solo de la arquitectura.

    Parámetros
    ----------
    hidden_layer_sizes : tuple[int]
        Neuronas de cada capa oculta (ReLU).
    dropout : float
        Dropout después de cada capa oculta.
    learning_rate, weight_decay : float
        Parámetros de AdamW.
    batch_size, max_epochs, patience : int
        Tamaño de lote, épocas máximas y paciencia del early stopping (sobre el AUC).
    validation_fraction : float
        Porción estratificada del entrenamiento usada solo para el early stopping.
    random_state : int
        Semilla de la partición interna y de la inicialización de los pesos.
    verbose : int
        Nivel de mensajes de Keras (0 = silencio).
    """

    def __init__(self, hidden_layer_sizes=(256, 256), dropout=0.1, learning_rate=1e-3,
                 weight_decay=1e-5, batch_size=512, max_epochs=100, patience=8,
                 validation_fraction=0.1, random_state=DEFAULT_RANDOM_STATE, verbose=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.verbose = verbose

    @staticmethod
    def _a_denso(X):
        # El OneHotEncoder devuelve una matriz dispersa; Keras necesita un array denso
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        return X.astype("float32")

    def fit(self, X, y):
        from tensorflow import keras
        from tensorflow.keras import layers

        keras.utils.set_random_seed(self.random_state)
        X = self._a_denso(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        y01 = (y == self.classes_[1]).astype("float32")

        capas = [layers.Input((X.shape[1],))]
        for h in self.hidden_layer_sizes:
            capas += [layers.Dense(h, activation="relu"), layers.Dropout(self.dropout)]
        capas.append(layers.Dense(1, activation="sigmoid"))
        self.model_ = keras.Sequential(capas, name="MLP")

        self.history_, self.n_epochs_ = _entrenar_keras_binario(
            self.model_, X, y01, learning_rate=self.learning_rate,
            weight_decay=self.weight_decay, batch_size=self.batch_size,
            max_epochs=self.max_epochs, patience=self.patience,
            validation_fraction=self.validation_fraction,
            random_state=self.random_state, verbose=self.verbose)
        self.n_params_ = self.model_.count_params()
        return self

    def predict_proba(self, X):
        p = self.model_.predict(self._a_denso(X), batch_size=4096, verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class FTTransformerClassifier(ClassifierMixin, BaseEstimator):
    """FT-Transformer (Gorishniy et al., 2021) para clasificación binaria sobre datos
    tabulares, en Keras y con la interfaz de scikit-learn.

    A diferencia del MLP, no recibe una matriz one-hot sino el **DataFrame original**:
    cada variable se convierte en un *token* (un vector de dimensión `d_token`) y los
    bloques Transformer aplican atención entre variables.

    - **Numéricas**: imputación con la mediana y estandarización (ajustadas en `fit`,
      así no hay fuga entre folds); el token es `x * w_j + b_j`, con un `w_j` y `b_j`
      propios de cada variable.
    - **Categóricas**: cada categoría tiene un **embedding** aprendido. El faltante
      tiene su propio token (índice 1) y las categorías que no aparecieron en el
      entrenamiento comparten otro (índice 0), en lugar de imputarlas con la moda.
    - Se agrega un token `[CLS]` al principio; después de los bloques, su vector
      resume a todas las variables y de ahí sale la probabilidad.

    Parámetros
    ----------
    d_token : int
        Dimensión de cada token.
    n_blocks, n_heads : int
        Cantidad de bloques Transformer y de cabezas de atención.
    attention_dropout, ffn_dropout : float
        Dropout en la atención y en la red feed-forward (valores del paper).
    ffn_factor : float
        Tamaño de la capa oculta de la feed-forward relativo a `d_token` (ReGLU).
    learning_rate, weight_decay, batch_size, max_epochs, patience,
    validation_fraction, random_state, verbose :
        Igual que en `MLPKerasClassifier` (mismo procedimiento de entrenamiento).

    Atributos tras `fit`
    --------------------
    numeric_features_, categorical_features_ : list[str]
    categories_ : dict[str, list]   categorías vistas por variable
    n_params_ : int
    """

    def __init__(self, d_token=64, n_blocks=3, n_heads=8, attention_dropout=0.2,
                 ffn_dropout=0.1, ffn_factor=4 / 3, learning_rate=3e-4, weight_decay=1e-5,
                 batch_size=512, max_epochs=100, patience=8, validation_fraction=0.1,
                 random_state=DEFAULT_RANDOM_STATE, verbose=0):
        self.d_token = d_token
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.attention_dropout = attention_dropout
        self.ffn_dropout = ffn_dropout
        self.ffn_factor = ffn_factor
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.verbose = verbose

    # ---------- preprocesamiento propio (se ajusta solo con el train) ----------
    def _ajustar_preproceso(self, X):
        self.numeric_features_ = X.select_dtypes(include="number").columns.tolist()
        self.categorical_features_ = [c for c in X.columns if c not in self.numeric_features_]
        num = X[self.numeric_features_].astype(float)
        self.medianas_ = num.median()
        num = num.fillna(self.medianas_)
        self.medias_, self.desvios_ = num.mean(), num.std(ddof=0).replace(0, 1.0)
        # 0 = categoría no vista en el train, 1 = faltante, 2.. = categorías vistas
        self.categories_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.categorical_features_}
        self._mapas = {c: {v: i + 2 for i, v in enumerate(cats)} for c, cats in self.categories_.items()}

    def _transformar(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FTTransformerClassifier recibe el DataFrame original (sin one-hot).")
        num = X[self.numeric_features_].astype(float).fillna(self.medianas_)
        num = ((num - self.medias_) / self.desvios_).to_numpy("float32")
        cat = np.column_stack([
            np.where(X[c].isna(), 1, X[c].astype(str).map(self._mapas[c]).fillna(0)).astype("int32")
            for c in self.categorical_features_
        ])
        return [num, cat]

    # ---------- arquitectura ----------
    def _construir(self):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        d, n_num = self.d_token, len(self.numeric_features_)
        cardinalidades = [len(self.categories_[c]) + 2 for c in self.categorical_features_]

        class TokenizadorNumerico(layers.Layer):
            def build(self, input_shape):
                self.w = self.add_weight(shape=(n_num, d), initializer="glorot_uniform", name="w")
                self.b = self.add_weight(shape=(n_num, d), initializer="zeros", name="b")
            def call(self, x):
                return x[..., None] * self.w + self.b          # (lote, n_num, d)

        class TokenCLS(layers.Layer):
            def build(self, input_shape):
                self.cls = self.add_weight(shape=(1, 1, d), initializer="glorot_uniform", name="cls")
            def call(self, x):
                return tf.concat([tf.tile(self.cls, [tf.shape(x)[0], 1, 1]), x], axis=1)

        x_num = layers.Input((n_num,), name="numericas")
        x_cat = layers.Input((len(cardinalidades),), dtype="int32", name="categoricas")
        # Un embedding por variable categórica (cada una con su propio vocabulario)
        t_cat = [layers.Embedding(card, d, name=f"emb_{c}")(x_cat[:, j:j + 1])
                 for j, (c, card) in enumerate(zip(self.categorical_features_, cardinalidades))]
        tokens = layers.Concatenate(axis=1)([TokenizadorNumerico(name="tok_num")(x_num), *t_cat])
        h = TokenCLS(name="cls")(tokens)

        oculta = max(1, int(d * self.ffn_factor))
        atenciones = []
        for b in range(self.n_blocks):
            # Atención multi-cabeza entre tokens (pre-normalización, conexión residual)
            z = layers.LayerNormalization(name=f"ln_att_{b}")(h) if b > 0 else h
            z, pesos = layers.MultiHeadAttention(self.n_heads, d // self.n_heads,
                                                 dropout=self.attention_dropout,
                                                 name=f"atencion_{b}")(z, z, return_attention_scores=True)
            atenciones.append(pesos)
            h = layers.Add()([h, z])
            # Feed-forward ReGLU: relu(a) * b
            z = layers.LayerNormalization(name=f"ln_ffn_{b}")(h)
            z = layers.Dense(2 * oculta, name=f"ffn1_{b}")(z)
            z = layers.Lambda(lambda t: tf.nn.relu(t[..., :oculta]) * t[..., oculta:])(z)
            z = layers.Dropout(self.ffn_dropout)(z)
            z = layers.Dense(d, name=f"ffn2_{b}")(z)
            h = layers.Add()([h, z])

        cls = layers.Lambda(lambda t: t[:, 0])(h)
        cls = layers.ReLU()(layers.LayerNormalization(name="ln_final")(cls))
        salida = layers.Dense(1, activation="sigmoid", name="salida")(cls)

        self.model_ = keras.Model([x_num, x_cat], salida, name="FT_Transformer")
        self._modelo_atencion = keras.Model([x_num, x_cat], atenciones)

    # ---------- interfaz scikit-learn ----------
    def fit(self, X, y):
        from tensorflow import keras

        keras.utils.set_random_seed(self.random_state)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        y01 = (y == self.classes_[1]).astype("float32")
        self._ajustar_preproceso(X)
        self._construir()
        self.history_, self.n_epochs_ = _entrenar_keras_binario(
            self.model_, self._transformar(X), y01, learning_rate=self.learning_rate,
            weight_decay=self.weight_decay, batch_size=self.batch_size,
            max_epochs=self.max_epochs, patience=self.patience,
            validation_fraction=self.validation_fraction,
            random_state=self.random_state, verbose=self.verbose)
        self.n_params_ = self.model_.count_params()
        return self

    def predict_proba(self, X):
        p = self.model_.predict(self._transformar(X), batch_size=4096, verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    # ---------- herramientas de interpretación ----------
    def atencion_por_variable(self, X):
        """Atención promedio que el token [CLS] le presta a cada variable, promediando
        cabezas, bloques y filas de X (como en Gorishniy et al., 2021). Devuelve una Serie
        ordenada de mayor a menor que suma 1 sin contar la atención del [CLS] a sí mismo."""
        pesos = self._modelo_atencion.predict(self._transformar(X), batch_size=2048, verbose=0)
        pesos = pesos if isinstance(pesos, list) else [pesos]
        # cada elemento: (filas, cabezas, consultas, claves); la consulta 0 es el [CLS]
        cls = np.mean([np.asarray(p)[:, :, 0, 1:].mean(axis=(0, 1)) for p in pesos], axis=0)
        nombres = self.numeric_features_ + self.categorical_features_
        s = pd.Series(cls / cls.sum(), index=nombres, name="atencion_cls")
        return s.sort_values(ascending=False)

    def embeddings_categoria(self, columna):
        """Vectores aprendidos para cada categoría de `columna` (DataFrame categoría × d_token).
        Incluye el token de faltante; no incluye el de categoría no vista."""
        w = self.model_.get_layer(f"emb_{columna}").get_weights()[0]
        indice = ["(faltante)"] + list(self.categories_[columna])
        return pd.DataFrame(w[1:], index=indice)
