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
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

import warnings
from time import perf_counter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, KernelPCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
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
        Cantidad de folds o esquema de validacion cruzada (default: 5).
    scoring : str o callable, opcional
        Metrica de scikit-learn a graficar; si es None usa el score por defecto
        del estimador.
    random_state : int, opcional
        Semilla para reproducibilidad al particionar los datos (default: 42).

    Devuelve
    --------
    matplotlib.figure.Figure
        Figura con las curvas de entrenamiento y validacion.
    """
    raise NotImplementedError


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
    """Recibe datos numericos y etiquetas opcionales; devuelve (fig, info).

    Proyecta con PCA, Kernel PCA RBF y t-SNE y muestra tres graficos juntos.
    Conserva la firma y las cuatro claves obligatorias acordadas en el proyecto.
    Las etiquetas se usan para colorear y describir, nunca para ajustar.

    Configuracion de la practica de Digits: gamma RBF=0.1, sin estandarizacion
    por columna, t-SNE con perplejidad 30, 1000 iteraciones e inicializacion PCA.
    X debe llegar con el preprocesamiento deseado (Digits: pixeles / 16).
    Para muestras pequenas se reducen la perplejidad y los vecinos de las
    metricas respetando sus limites. Se requieren al menos 5 filas y 2 columnas.

    info incluye pca, kpca, tsne y pca_explained_variance_ratio, ademas de
    metrics, models, parameters y los demas resultados descriptivos del notebook.
    Las metricas son exploratorias, no desempeno predictivo con datos nuevos.
    """
    datos = check_array(X, dtype=np.float64, ensure_min_samples=5,
                        ensure_min_features=2, copy=True)
    n = len(datos)
    detalle = _explore_2d_detallado(
        datos, labels=labels, standardize=False, gamma=0.1,
        perplexity=min(30.0, float(n - 1)), random_state=random_state,
        max_iter=1000, n_neighbors=min(10, (n - 1) // 2), show=True,
    )
    info = dict(detalle)
    info.update({
        "pca": detalle["embeddings"]["PCA"],
        "kpca": detalle["embeddings"]["Kernel PCA (RBF)"],
        "tsne": detalle["embeddings"]["t-SNE"],
        "pca_explained_variance_ratio": detalle["pca_variance_ratio"],
    })
    return detalle["figure"], info


def profile_clusters(X, labels, X_scaled=None):
    #Recibe gastos originales y etiquetas; devuelve perfil, desvíos y silueta
    """Recibe gastos originales y etiquetas; devuelve summary, pct_diff y silhouette.

    summary contiene cantidades, porcentajes y medias aritmeticas originales;
    pct_diff compara esas medias con el promedio general de todos los clientes.
    X_scaled permite suministrar el espacio exacto usado para formar los grupos.
    Para la practica 6 se debe pasar X_scaled=Z_final (log1p + StandardScaler).
    Si se omite, la silueta se calcula sobre X original, tal como establece el
    contrato existente del repositorio. No vuelve a ajustar K-means ni modifica X.
    Con k=1 o k=n, la silueta no esta definida y se devuelve NaN."""
    tabla = validar_gastos(X)

    if isinstance(labels, pd.Series) and not labels.index.equals(tabla.index):
        raise ValueError(
            "El índice de labels debe coincidir exactamente con el de X."
        )

    etiquetas = np.asarray(labels)

    if (
        etiquetas.ndim != 1
        or len(etiquetas) != len(tabla)
        or pd.isna(etiquetas).any()
    ):
        raise ValueError(
            "Se necesita una etiqueta no faltante por fila, en el mismo orden."
        )

    if -1 in pd.unique(etiquetas):
        raise ValueError(
            "La etiqueta -1 representa ruido; analizarlo por separado de los grupos."
        )

    grupos = pd.Series(etiquetas, index=tabla.index, name="Grupo")

    #Las medias se calculan sobre los gastos originales, no sobre los centroides
    medias = tabla.groupby(grupos, sort=True).mean()
    cantidades = grupos.value_counts().reindex(medias.index).astype(int)

    perfil = pd.concat([
        cantidades.rename("n_clientes"),
        (100 * cantidades / len(tabla)).rename("%_clientes"),
        medias
    ], axis=1)

    #Diferencia (%) = 100 × (media del grupo / media general − 1)
    #Si la media general es cero, se devuelve NaN
    promedio_global = tabla.mean().replace(0, np.nan)
    desvios_pct = (
        medias.div(promedio_global, axis="columns") - 1.0
    ) * 100

    # Se respeta el contrato del repositorio: sin X_scaled se usa X original.
    if X_scaled is None:
        espacio = tabla.to_numpy(copy=True)
    else:
        if (
            isinstance(X_scaled, pd.DataFrame)
            and not X_scaled.index.equals(tabla.index)
        ):
            raise ValueError(
                "X_scaled debe conservar el índice y orden de X."
            )

        espacio = check_array(X_scaled, dtype=float)

        if espacio.shape[0] != len(tabla):
            raise ValueError(
                "X_scaled debe tener una fila por observación de X."
            )

    #La silueta sólo está definida si hay entre 2 y n−1 grupos
    k = len(medias)
    silueta = (
        float(silhouette_score(espacio, etiquetas))
        if 2 <= k < len(tabla)
        else float("nan")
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


# Auxiliares de las practicas 5 y 6 (Integrante 3).

def misma_clase_en_vecindario(Z, labels, k=10):
    #Recibe coordenadas y etiquetas.Devuelve la fracción de vecinos de igual clase
    """Recibe coordenadas y etiquetas; devuelve la fraccion de vecinos de igual clase."""
    vecinos = NearestNeighbors(n_neighbors=k).fit(Z)

    #Se excluye la propia observación de sus vecinos
    indices = vecinos.kneighbors(return_distance=False)
    labels = np.asarray(labels)

    #Mide homogeneidad de clases; no es accuracy predictiva
    return float(np.mean(labels[indices] == labels[:, None]))

def medir_proyeccion(X_original, Z, labels=None, k=10):
    #Recibe datos originales, su proyección y etiquetas opcionales. Devuelve métricas locales
    #Se conserva el orden de las filas y el preprocesamiento del proyector

    #Trustworthiness mide fidelidad local: varía entre 0 y 1; mayor es mejor
    """Recibe datos, su proyeccion y etiquetas opcionales; devuelve metricas locales."""
    resultado = {
        "Trustworthiness": float(
            trustworthiness(X_original, Z, n_neighbors=k, metric="euclidean")
        )
    }

    #Si hay etiquetas, se calcula el porcentaje de vecinos de igual clase
    if labels is not None:
        resultado["Vecinos misma clase (%)"] = (
            100 * misma_clase_en_vecindario(Z, labels, k)
        )

    return resultado

def dibujar_proyeccion(ax, Z, labels=None, title="Proyección 2D"):
    #Recibe un eje, coordenadas y etiquetas opcionales.Devuelve el eje con la proyección
    #Las etiquetas sólo determinan el color de los puntos

    """Recibe un eje y coordenadas 2D; devuelve el eje, coloreado si recibe etiquetas."""
    if labels is None:
        ax.scatter(
            Z[:, 0], Z[:, 1],
            s=10, alpha=0.65, color="#1E2761"
        )
    else:
        codigos, niveles = pd.factorize(np.asarray(labels), sort=False)
        cmap = plt.get_cmap(
            "tab10" if len(niveles) <= 10 else "tab20",
            len(niveles)
        )

        for indice, nivel in enumerate(niveles):
            mascara = codigos == indice
            ax.scatter(
                Z[mascara, 0], Z[mascara, 1],
                s=10, alpha=0.65,
                color=cmap(indice), label=str(nivel), linewidths=0
            )

    ax.set(title=title, xlabel="Coordenada 1", ylabel="Coordenada 2")
    return ax

def validar_gastos(X):
    """Recibe gastos originales; devuelve una copia numerica validada, sin imputar ni eliminar filas."""
    tabla = (
        X.copy(deep=True)
        if isinstance(X, pd.DataFrame)
        else pd.DataFrame(X).copy()
    )

    if tabla.empty or not tabla.columns.is_unique:
        raise ValueError("Se necesitan filas y columnas con nombres únicos.")

    tabla = tabla.apply(pd.to_numeric, errors="raise").astype(float)
    valores = tabla.to_numpy()

    if not np.isfinite(valores).all() or (valores < 0).any():
        raise ValueError(
            "Los gastos deben ser finitos, sin faltantes y no negativos."
        )

    if {"n_clientes", "%_clientes"} & set(tabla.columns):
        raise ValueError(
            "Esos nombres de columna están reservados para el resumen del perfil."
        )

    return tabla

def crear_preprocesador():
    #Primero aplica log(1+x) para reducir la asimetría y admitir ceros
    #Después estandariza las variables para llevarlas a escalas comparables
    """No recibe argumentos; devuelve un Pipeline sin ajustar con log1p y StandardScaler."""
    return Pipeline([
        (
            "log1p",
            FunctionTransformer(
                np.log1p,
                validate=True,
                feature_names_out="one-to-one"
            )
        ),
        ("escalado", StandardScaler()),
    ])

def comparar_k(Z, ks=tuple(range(1, 11)), *, random_state=42, n_init=20):
    #Recibe datos transformados y valores de k. Devuelve una tabla comparativa y los modelos
    """Recibe datos transformados y valores de k; devuelve la tabla comparativa y los modelos."""
    datos = check_array(Z, dtype=float, ensure_min_samples=3)
    ks = sorted(set(ks))

    if any(
        not isinstance(k, (int, np.integer)) or not 1 <= k < len(datos)
        for k in ks
    ):
        raise ValueError(
            "Cada k debe ser un entero entre 1 y n_observaciones-1."
        )

    filas, modelos = [], {}

    for k in ks:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)

            modelo = KMeans(
                n_clusters=int(k),
                init="k-means++",
                n_init=n_init,
                random_state=random_state,
                algorithm="lloyd"
            ).fit(datos)

        labels = modelo.labels_
        tamanios = pd.Series(labels).value_counts()

        if len(tamanios) != k:
            raise ValueError(
                "No se obtuvieron k grupos distintos; revisar datos repetidos y k."
            )

        #La silueta se calcula en el espacio transformada. Para k=1 no está definida
        sil = float(silhouette_score(datos, labels)) if k > 1 else np.nan

        filas.append({
            "k": int(k),
            "Inercia": float(modelo.inertia_),
            "Silueta": sil,
            "Grupo menor": int(tamanios.min()),
            "Grupo mayor": int(tamanios.max())
        })

        modelos[int(k)] = modelo

    return pd.DataFrame(filas).set_index("k"), modelos

def elegir_k(tabla, tolerancia=0.02):
    #Recibe la tabla comparativa y una tolerancia. Devuelve el k elegido, su justificación y la tabla ampliada
    """Recibe la tabla y una tolerancia; devuelve k, su justificacion y la tabla ampliada."""
    if not np.isfinite(tolerancia) or tolerancia < 0:
        raise ValueError("La tolerancia de silueta debe ser no negativa.")

    curva = tabla.sort_index().copy()

    if (
        len(curva) < 3
        or curva["Inercia"].iloc[0] <= curva["Inercia"].iloc[-1]
    ):
        raise ValueError(
            "Se necesita una curva de al menos tres k con reducción de inercia."
        )

    #Se normalizan ambos ejes para buscar el codo
    xx = curva.index.to_numpy(dtype=float)
    x_norm = (xx - xx.min()) / (xx.max() - xx.min())

    yy = curva["Inercia"].to_numpy()
    y_norm = (yy - yy[-1]) / (yy[0] - yy[-1])

    #Se busca la mayor separación respecto de la recta que une los extremos
    curva["Separación de la recta"] = (1 - x_norm) - y_norm
    interiores = curva.iloc[1:-1]
    mayor_desvio = float(interiores["Separación de la recta"].max())

    #Se adopta 0.05 como umbral descriptivo para considerar claro el codo
    k_codo = (
        int(interiores["Separación de la recta"].idxmax())
        if mayor_desvio > 0.05 else None
    )

    siluetas = curva["Silueta"].dropna()
    max_sil = float(siluetas.max())

    #Ante un empate numérico en silueta, se prefiere el menor k
    empatados = siluetas.index[
        np.isclose(siluetas, max_sil, rtol=0, atol=1e-10)
    ]
    k_silueta = int(min(empatados))

    #Se acepta el k del codo si su silueta está dentro de la tolerancia del máximo. En caso contrario, se elige la mayor silueta.
    if (
        k_codo is not None
        and float(curva.loc[k_codo, "Silueta"]) >= max_sil - tolerancia
    ):
        elegido = k_codo
        motivo = (
            f"El codo propone k={k_codo}; su silueta queda dentro de la "
            f"tolerancia {tolerancia:.2f} respecto del máximo. "
            "Se elige ese k."
        )
    else:
        elegido = k_silueta

        if k_codo is None:
            motivo = (
                "La heurística no identifica un codo claro. "
                f"Se elige k={k_silueta}, que tiene la mayor silueta."
            )
        else:
            motivo = (
                f"El codo propone k={k_codo}, pero su silueta queda a más "
                f"de {tolerancia:.2f} puntos del máximo. "
                f"Se elige k={k_silueta}, que tiene la mayor silueta."
            )

    detalle = {
        "k_codo": k_codo,
        "k_silueta": k_silueta,
        "k_elegido": elegido,
        "silueta_maxima": max_sil,
        "tolerancia": float(tolerancia),
        "separacion_maxima_recta": mayor_desvio,
        "motivo": motivo
    }

    return elegido, detalle, curva

def describir_perfiles(perfil, desvios_pct, *, nombres=None, umbral=25.0):
    #Recibe perfiles y diferencias porcentuales. Devuelve nombres y descripciones por grupo
    """Recibe perfiles y desvios porcentuales; devuelve nombres y descripciones por grupo."""
    if not np.isfinite(umbral) or umbral <= 0:
        raise ValueError("El umbral debe ser positivo.")

    nombres = nombres or {}
    columnas = list(desvios_pct.columns)

    #Promedio general ponderado por la cantidad de clientes de cada grupo
    media_general = (
        perfil[columnas].mul(perfil["n_clientes"], axis=0).sum()
        / perfil["n_clientes"].sum()
    )
    gasto_global = float(media_general.sum())

    filas = []

    for grupo, desvios in desvios_pct.iterrows():
        altos = desvios[desvios >= umbral].sort_values(ascending=False)
        bajos = desvios[desvios <= -umbral].sort_values()

        traducir = lambda columnas: ", ".join(
            nombres.get(c, str(c)) for c in columnas
        )

        #El nombre destaca hasta dos rubros y prioriza los de mayor gasto
        if len(altos):
            nombre = f"Mayor gasto en {traducir(altos.index[:2])}"
        elif len(bajos):
            nombre = f"Menor gasto en {traducir(bajos.index[:2])}"
        else:
            nombre = "Gastos próximos al promedio general"

        detalles = []

        if len(altos):
            detalles.append(
                "Por encima del promedio: "
                + "; ".join(
                    f"{nombres.get(c, c)} {v:+.1f}%"
                    for c, v in altos.items()
                )
                + "."
            )

        if len(bajos):
            detalles.append(
                "Por debajo del promedio: "
                + "; ".join(
                    f"{nombres.get(c, c)} {v:+.1f}%"
                    for c, v in bajos.items()
                )
                + "."
            )

        if not detalles:
            detalles.append(
                f"Ningún rubro supera el umbral descriptivo de ±{umbral:g}%."
            )

        gasto_grupo = float(perfil.loc[grupo, columnas].sum())
        diferencia_total = (
            100 * (gasto_grupo / gasto_global - 1)
            if gasto_global > 0 else np.nan
        )

        texto = (
            f"Agrupa {int(perfil.loc[grupo, 'n_clientes'])} clientes "
            f"({perfil.loc[grupo, '%_clientes']:.1f}% del total). "
            + " ".join(detalles)
            + f" Gasto anual total medio: {gasto_grupo:,.1f} u.m.; "
            f"diferencia respecto del total medio general: "
            f"{diferencia_total:+.1f}%. "
            "El nombre resume medias; no identifica con certeza "
            "un tipo de establecimiento."
        )

        filas.append({
            "Grupo": grupo,
            "Nombre propuesto": nombre,
            "Interpretación": texto
        })

    return pd.DataFrame(filas).set_index("Grupo")

def _explore_2d_detallado(X, labels=None, *, standardize=False, gamma=None,
               perplexity=30.0, random_state=42, max_iter=1000,
               n_neighbors=10, show=True):

    #Recibe datos y etiquetas opcionales. Devuelve proyecciones, modelos, métricas y gráficos
    #Se validan los datos y se trabaja con una copia
    """Implementacion de la practica: devuelve el diccionario detallado de proyecciones."""
    X_original = check_array(
        X, dtype=np.float64, ensure_min_samples=5,
        ensure_min_features=2, copy=True
    )
    n, p = X_original.shape

    if np.all(np.ptp(X_original, axis=0) == 0):
        raise ValueError("X no presenta variación entre observaciones.")

    if not np.isfinite(perplexity) or not 0 < perplexity < n:
        raise ValueError(
            "perplexity debe ser positivo y menor que la cantidad de filas."
        )

    if not isinstance(max_iter, (int, np.integer)) or max_iter < 300:
        raise ValueError("max_iter debe ser un entero >= 300.")

    #n_neighbors corresponde a las métricas, no al ajuste de t-SNE
    if not isinstance(n_neighbors, (int, np.integer)) or not 1 <= n_neighbors < n / 2:
        raise ValueError(
            "n_neighbors debe ser un entero positivo menor que n/2."
        )

    #Las etiquetas se usan para colorear y describir, no para ajustar
    labels_array = None
    if labels is not None:
        labels_array = np.asarray(labels)

        if labels_array.ndim != 1 or len(labels_array) != n:
            raise ValueError(
                "labels debe ser un vector con una etiqueta por fila."
            )

        if pd.isna(labels_array).any():
            raise ValueError("labels no puede contener etiquetas faltantes.")

    #Si gamma=None, se utiliza 1/número de variables
    gamma_usado = 1.0 / p if gamma is None else float(gamma)

    if not np.isfinite(gamma_usado) or gamma_usado <= 0:
        raise ValueError("gamma debe ser un número positivo y finito.")

    #Los tres métodos reciben los mismos datos y el mismo preprocesamiento
    scaler = StandardScaler() if standardize else None
    X_work = (
        scaler.fit_transform(X_original)
        if scaler is not None else X_original.copy()
    )

    #La inicialización PCA de t-SNE no reduce sus datos de entrada: t-SNE recibe todas las variables de X_work
    modelos = {
        "PCA": PCA(
            n_components=2,
            svd_solver="full"
        ),
        "Kernel PCA (RBF)": KernelPCA(
            n_components=2,
            kernel="rbf",
            gamma=gamma_usado,
            eigen_solver="arpack",
            random_state=random_state
        ),
        "t-SNE": TSNE(
            n_components=2,
            perplexity=float(perplexity),
            learning_rate="auto",
            max_iter=int(max_iter),
            init="pca",
            random_state=random_state,
            method="barnes_hut",
            angle=0.5
        ),
    }

    coordenadas, registros = {}, []

    for nombre, modelo in modelos.items():
        comienzo = perf_counter()
        Z = modelo.fit_transform(X_work)

        segundos = perf_counter() - comienzo
        coordenadas[nombre] = Z

        fila = {"Método": nombre, "Ajuste (s)": segundos}
        fila.update(
            medir_proyeccion(X_work, Z, labels_array, n_neighbors)
        )
        registros.append(fila)

    #Proporción de varianza explicada por cada componente de PCA
    varianza = modelos["PCA"].explained_variance_ratio_.copy()

    titulos = {
        "PCA": f"PCA | varianza en 2D: {100 * varianza.sum():.2f}%",
        "Kernel PCA (RBF)": f"Kernel PCA RBF | gamma={gamma_usado:g}",
        "t-SNE": f"t-SNE | perplejidad={perplexity:g}",
    }

    #Se muestran las tres proyecciones una al lado de la otra
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for ax, (nombre, Z) in zip(axes, coordenadas.items()):
        dibujar_proyeccion(ax, Z, labels_array, titulos[nombre])

    axes[0].set(
        xlabel="Componente principal 1",
        ylabel="Componente principal 2"
    )

    if labels_array is not None:
        handles, nombres = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, nombres,
            loc="lower center",
            ncol=min(10, len(nombres)),
            title="Etiqueta (usada sólo para colorear)",
            frameon=False
        )

    fig.suptitle("Mismas observaciones y mismo preprocesamiento")
    fig.tight_layout(
        rect=(0, 0.13 if labels_array is not None else 0, 1, 0.94)
    )

    if show:
        plt.show()

    return {
        "embeddings": coordenadas,
        "models": modelos,
        "scaler": scaler,
        "X_prepared": X_work,
        "metrics": pd.DataFrame(registros).set_index("Método"),
        "pca_variance_ratio": varianza,
        "figure": fig,
        "axes": axes,
        "parameters": {
            "n_samples": n,
            "n_features": p,
            "standardize": bool(standardize),
            "gamma_rbf": gamma_usado,
            "perplexity": float(perplexity),
            "random_state": int(random_state),
            "max_iter": int(max_iter),
            "n_neighbors_metrics": int(n_neighbors)
        }
    }


# Ejercicio 3: funciones del Integrante 3, basadas en su notebook de SVM.
# Los nombres _SVM_* mantienen la configuracion sin interferir con otros ejercicios.
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

_SVM_KERNELS = ('linear', 'poly', 'rbf')
_SVM_C_VALUES = (0.1, 1.0, 100.0)
_SVM_GAMMA_VALUES = (0.01, 0.1, 1.0)
_SVM_POLY_DEGREE = 3
_SVM_POLY_COEF0 = 1.0
_SVM_GRID_SIZE = 200
_SVM_MAX_ITER = 500000
_SVM_K_FOLDS = 5


def crear_modelo(kernel: str, C: float, gamma: float) -> Pipeline:
    #Recibe kernel, C y gamma. Devuelve un Pipeline sin entrenar
    """Recibe kernel, C y gamma; devuelve un Pipeline sin entrenar."""
    if kernel not in _SVM_KERNELS or C <= 0 or gamma <= 0:
        raise ValueError(
            "Usar un kernel previsto y valores positivos de C y gamma."
        )

    #StandardScaler centra y escala las variables
    #En la validación cruzada, se ajusta sólo con el entrenamiento de cada fold
    #En el kernel polinómico, degree=3 y coef0=1 se mantienen fijos
    #En el kernel lineal, gamma es ignorado por el algoritmo

    return Pipeline([
        ("escalado", StandardScaler()),
        ("svm", SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            degree=_SVM_POLY_DEGREE,
            coef0=_SVM_POLY_COEF0,
            random_state=DEFAULT_RANDOM_STATE,
            max_iter=_SVM_MAX_ITER,
        )),
    ])

def entrenar_comparar(X_train, y_train):
    #Recibe los datos de entrenamiento; devuelve métricas y modelos ajustados
    #Se comparan las configuraciones mediante los mismos cinco folds estratificados
    """Recibe entrenamiento; devuelve metricas y modelos de las 27 combinaciones."""
    cv = StratifiedKFold(
        n_splits=_SVM_K_FOLDS,
        shuffle=True,
        random_state=DEFAULT_RANDOM_STATE
    )
    folds = list(cv.split(X_train, y_train))
    resultados, modelos = [], {}

    for kernel in _SVM_KERNELS:
        for C in _SVM_C_VALUES:
            for gamma in _SVM_GAMMA_VALUES:
                modelo = crear_modelo(kernel, C, gamma)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)

                    modelo.fit(X_train, y_train)

                    #Cada ajuste de validación utiliza sólo el entrenamiento de su fold
                    scores = cross_val_score(
                        modelo,
                        X_train,
                        y_train,
                        cv=folds,
                        scoring="accuracy",
                        n_jobs=1,
                        error_score="raise",
                    )

                svm = modelo.named_steps["svm"]

                if svm.fit_status_ != 0:
                    raise RuntimeError(
                        f"No convergió: {kernel}, C={C}, gamma={gamma}"
                    )

                acc_train = accuracy_score(
                    y_train, modelo.predict(X_train)
                )

                #Se informa accuracy de entrenamiento, media y desvío de CV y vectores soporte
                #El desvío entre folds no es un intervalo de confianza
                resultados.append({
                    "kernel": kernel,
                    "C": C,
                    "gamma": gamma,
                    "gamma_utilizado": kernel != "linear",
                    "accuracy_train": float(acc_train),
                    "accuracy_cv_media": float(np.mean(scores)),
                    "accuracy_cv_desvio": float(np.std(scores, ddof=0)),
                    "brecha_train_cv": float(acc_train - np.mean(scores)),
                    "vectores_soporte": int(np.sum(svm.n_support_)),
                    "vs_clase_0": int(svm.n_support_[0]),
                    "vs_clase_1": int(svm.n_support_[1]),
                })

                modelos[(kernel, C, gamma)] = modelo

    return pd.DataFrame(resultados), modelos

def plot_svc_decision_function(model, X, y, ax=None, plot_support=True, limits=None):
    #Recibe un modelo entrenado y datos 2D. Devuelve el eje con la frontera
    """Recibe un Pipeline entrenado y datos 2D; devuelve el eje con la frontera."""
    X, y = np.asarray(X), np.asarray(y)

    if X.ndim != 2 or X.shape[1] != 2 or len(X) != len(y):
        raise ValueError(
            "El gráfico requiere X con dos columnas e igual cantidad de etiquetas."
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    if limits is None:
        limits = (
            X[:, 0].min() - 0.5,
            X[:, 0].max() + 0.5,
            X[:, 1].min() - 0.5,
            X[:, 1].max() + 0.5,
        )

    xmin, xmax, ymin, ymax = limits

    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, _SVM_GRID_SIZE),
        np.linspace(ymin, ymax, _SVM_GRID_SIZE),
    )

    xy = np.c_[xx.ravel(), yy.ravel()]
    Z = model.decision_function(xy).reshape(xx.shape)

    ax.contourf(
        xx, yy, (Z >= 0).astype(int),
        levels=[-0.5, 0.5, 1.5],
        cmap=ListedColormap(["#DCEAF7", "#FBE3D2"]),
        alpha=0.9,
    )

    levels = [v for v in (-1, 0, 1) if Z.min() <= v <= Z.max()]

    #La línea continua representa la frontera y las discontinuas, referencias del margen
    #Con kernels no lineales, esas referencias no están a distancia constante en estos ejes
    if levels:
        ax.contour(
            xx, yy, Z,
            levels=levels,
            colors="black",
            alpha=0.75,
            linewidths=[1.4 if v == 0 else 0.7 for v in levels],
            linestyles=["-" if v == 0 else "--" for v in levels],
        )
    ax.scatter(
        X[:, 0], X[:, 1],
        c=y,
        cmap=ListedColormap(["#2369A0", "#D66926"]),
        vmin=0,
        vmax=1,
        s=24,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )

    if plot_support:
        #Se convierten las coordenadas de los vectores soporte a unidades originales
        soporte = model.named_steps["escalado"].inverse_transform(
            model.named_steps["svm"].support_vectors_
        )
        #Los círculos huecos señalan los vectores soporte
        ax.scatter(
            soporte[:, 0], soporte[:, 1],
            s=85,
            facecolors="none",
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )

    ax.set(
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        xlabel="Variable 1",
        ylabel="Variable 2",
    )
    ax.set_aspect("equal", adjustable="box")

    return ax

def graficar_combinaciones(modelos, resultados, X_train, y_train):
    #Recibe modelos, métricas y datos de entrenamiento. Devuelve una figura por kernel
    """Recibe modelos, metricas y entrenamiento; devuelve una figura 3x3 por kernel."""
    figuras = {}

    limites = (
        X_train[:, 0].min() - 0.5,
        X_train[:, 0].max() + 0.5,
        X_train[:, 1].min() - 0.5,
        X_train[:, 1].max() + 0.5,
    )

    leyenda = [
        Line2D(
            [], [], marker="o", linestyle="none",
            color="#2369A0", label="Clase 0"
        ),
        Line2D(
            [], [], marker="o", linestyle="none",
            color="#D66926", label="Clase 1"
        ),
        Line2D(
            [], [], marker="o", linestyle="none",
            markerfacecolor="none", markeredgecolor="black",
            label="Vector soporte de train"
        ),
        Line2D(
            [], [], color="black",
            label="Frontera: f(x) = 0"
        ),
        Line2D(
            [], [], color="black", linestyle="--",
            label="Referencias: f(x) = ±1"
        ),
    ]

    for kernel in _SVM_KERNELS:
        fig, axes = plt.subplots(
            3, 3, figsize=(15, 13),
            sharex=True, sharey=True
        )

        for i, C in enumerate(_SVM_C_VALUES):
            for j, gamma in enumerate(_SVM_GAMMA_VALUES):
                ax = axes[i, j]
                modelo = modelos[(kernel, C, gamma)]

                fila = resultados.loc[
                    (resultados["kernel"] == kernel)
                    & (resultados["C"] == C)
                    & (resultados["gamma"] == gamma)
                ].iloc[0]

                plot_svc_decision_function(
                    modelo, X_train, y_train,
                    ax=ax, limits=limites
                )

                gamma_label = f"{gamma:g}"
                if kernel == "linear":
                    gamma_label += " (ignorado)"

                ax.set_title(
                    f"C = {C:g}; gamma = {gamma_label}\n"
                    f"Train: {fila['accuracy_train']:.3f}; "
                    f"CV: {fila['accuracy_cv_media']:.3f} "
                    f"± {fila['accuracy_cv_desvio']:.3f}; "
                    f"VS: {int(fila['vectores_soporte'])}",
                    fontsize=9,
                )

        fig.suptitle(
            f"SVM con kernel {kernel}: comparación de C y gamma",
            fontsize=16
        )

        fig.legend(
            handles=leyenda,
            loc="lower center",
            ncol=3,
            fontsize=10
        )

        fig.text(
            0.5, 0.075,
            "Puntos: entrenamiento. CV: accuracy media ± desvío "
            "entre los mismos 5 folds.\n"
            "Con kernels no lineales, f(x)=±1 no implica "
            "distancia constante en estos ejes.",
            ha="center",
            fontsize=9,
        )

        fig.tight_layout(
            rect=(0, 0.12, 1, 0.95),
            h_pad=4.0
        )

        figuras[f"fronteras_{kernel}"] = fig

    return figuras
