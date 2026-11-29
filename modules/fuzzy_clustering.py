"""Agrupamiento difuso (Fuzzy C-Means) para alertas de ciberseguridad.

Este módulo cubre la Unidad 5 del temario de Sistemas Difusos. Utiliza las
variables ``Reputacion_IP`` y ``Severidad_Evento`` para agrupar alertas y
generar gráficas que apoyan la interpretación de los clústeres.

Es independiente de la interfaz web para poder probarlo por separado y
reutilizarlo en la generación del reporte PDF.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz

CLUSTER_COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261"]

FEATURES = ["Reputacion_IP", "Severidad_Evento"]


def _extract_features(df):
    """Devuelve las variables de agrupamiento como un arreglo de forma 2 x n."""
    return df[FEATURES].to_numpy(dtype=float).T


def _cluster_color(index):
    """Devuelve un color de la paleta, ciclando si hay más de cinco clústeres."""
    return CLUSTER_COLORS[index % len(CLUSTER_COLORS)]


def apply_fcm(df, n_clusters=3, m=2.0):
    """Aplica Fuzzy C-Means a las alertas y genera su gráfica de dispersión.

    Args:
        df: DataFrame de alertas con ``Reputacion_IP`` y ``Severidad_Evento``.
        n_clusters: Número de clústeres difusos (por defecto 3).
        m: Exponente de difusificación (por defecto 2.0).

    Returns:
        tuple: ``(figura, df_con_clusters, fpc)``. Si no hay suficientes
        filas, devuelve ``(None, None, "Datos insuficientes para FCM")``.
    """
    if df is None or len(df) < n_clusters:
        return None, None, "Datos insuficientes para FCM"

    data = _extract_features(df)

    cntr, u, _u0, _d, _jm, _p, fpc = fuzz.cluster.cmeans(
        data,
        c=n_clusters,
        m=m,
        error=0.005,
        maxiter=1000,
        init=None,
    )

    etiquetas = np.argmax(u, axis=0)

    df_con_clusters = df.copy()
    df_con_clusters["Cluster_Asignado"] = etiquetas

    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(n_clusters):
        mascara = etiquetas == i
        ax.scatter(
            data[0, mascara],
            data[1, mascara],
            color=_cluster_color(i),
            label=f"Clúster {i}",
            alpha=0.75,
            edgecolors="white",
            linewidths=0.5,
            s=55,
        )

    ax.scatter(
        cntr[:, 0],
        cntr[:, 1],
        marker="X",
        s=240,
        facecolors="white",
        edgecolors="black",
        linewidths=2,
        zorder=5,
        label="Centroides",
    )

    ax.set_title(
        f"Agrupamiento FCM de alertas (FPC = {fpc:.3f})",
        fontweight="bold",
    )
    ax.set_xlabel("Reputación IP")
    ax.set_ylabel("Severidad del Evento")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return fig, df_con_clusters, float(fpc)


def plot_fpc_vs_clusters(df, max_clusters=6):
    """Gráfica el FPC para distintos números de clústeres.

    Prueba valores de ``c`` desde 2 hasta ``max_clusters`` (o hasta la
    cantidad de filas disponibles, si es menor) y marca con un círculo rojo
    el valor de ``c`` que produce el mayor coeficiente de partición difusa.

    Args:
        df: DataFrame de alertas con ``Reputacion_IP`` y ``Severidad_Evento``.
        max_clusters: Número máximo de clústeres a probar.

    Returns:
        matplotlib.figure.Figure: Figura con la gráfica de FPC contra ``c``.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    n_muestras = 0 if df is None else len(df)
    limite_superior = min(int(max_clusters), n_muestras)
    valores_c = list(range(2, limite_superior + 1))

    if not valores_c:
        ax.text(
            0.5,
            0.5,
            "Datos insuficientes para calcular FPC",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("FPC vs. número de clústeres", fontweight="bold")
        ax.set_xlabel("Número de clústeres (c)")
        ax.set_ylabel("Coeficiente de partición difusa (FPC)")
        fig.tight_layout()
        return fig

    data = _extract_features(df)
    fpc_valores = []

    for c in valores_c:
        _cntr, _u, _u0, _d, _jm, _p, fpc = fuzz.cluster.cmeans(
            data,
            c=c,
            m=2.0,
            error=0.005,
            maxiter=1000,
            init=None,
        )
        fpc_valores.append(float(fpc))

    ax.plot(
        valores_c,
        fpc_valores,
        marker="o",
        color="#457B9D",
        linewidth=2,
        label="FPC",
    )

    mejor_indice = int(np.argmax(fpc_valores))
    mejor_c = valores_c[mejor_indice]
    mejor_fpc = fpc_valores[mejor_indice]

    ax.scatter(
        [mejor_c],
        [mejor_fpc],
        s=170,
        color="red",
        edgecolors="darkred",
        linewidths=1.5,
        zorder=5,
        label=f"Mayor FPC (c={mejor_c})",
    )
    ax.annotate(
        f"{mejor_fpc:.3f}",
        (mejor_c, mejor_fpc),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=9,
        color="darkred",
    )

    ax.set_title(
        "Coeficiente de partición difusa (FPC) vs. número de clústeres",
        fontweight="bold",
    )
    ax.set_xlabel("Número de clústeres (c)")
    ax.set_ylabel("Coeficiente de partición difusa (FPC)")
    ax.set_xticks(valores_c)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return fig


def get_cluster_summary(df_con_clusters):
    """Resume las alertas agrupadas por clúster.

    Args:
        df_con_clusters: DataFrame que incluye la columna
            ``Cluster_Asignado``.

    Returns:
        pandas.DataFrame: Resumen con la cantidad de alertas y los promedios
        de reputación, severidad y, si existe, prioridad Mamdani.
    """
    agregaciones = {
        "Cantidad_Alertas": ("Reputacion_IP", "size"),
        "Promedio_Reputacion_IP": ("Reputacion_IP", "mean"),
        "Promedio_Severidad_Evento": ("Severidad_Evento", "mean"),
    }

    if "Prioridad_Mamdani" in df_con_clusters.columns:
        agregaciones["Promedio_Prioridad_Mamdani"] = (
            "Prioridad_Mamdani",
            "mean",
        )

    resumen = (
        df_con_clusters.groupby("Cluster_Asignado", dropna=False)
        .agg(**agregaciones)
        .reset_index()
    )

    return resumen

