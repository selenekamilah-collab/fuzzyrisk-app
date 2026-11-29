"""Lógica difusa para la evaluación de alertas de ciberseguridad.

Este módulo cubre las Unidades 2, 3 y 4 del temario de Sistemas Difusos:
conjuntos difusos y sus propiedades, funciones de membresía, inferencia
Mamdani y evaluación de un sistema de control difuso.

Es independiente de la interfaz web para poder probarlo por separado y
reutilizarlo en la generación del reporte PDF.
"""

import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Funciones de membresía: (tipo, parámetros)
IP_MFS = {
    "Mala": ("trapmf", [0, 0, 2, 4]),
    "Desconocida": ("trimf", [2, 5, 8]),
    "Buena": ("trapmf", [6, 8, 10, 10]),
}

SEVERIDAD_MFS = {
    "Baja": ("trapmf", [0, 0, 3, 5]),
    "Media": ("trimf", [3, 5, 7]),
    "Crítica": ("trapmf", [5, 7, 10, 10]),
}

PRIORIDAD_MFS = {
    "Baja": ("trapmf", [0, 0, 20, 40]),
    "Media": ("trimf", [30, 50, 70]),
    "Urgente": ("trapmf", [60, 80, 100, 100]),
}

# Tolerancia usada para considerar que una membresía es aproximadamente 0.5.
CROSSOVER_TOLERANCE = 0.01


def get_universes():
    """Devuelve los universos de discurso del sistema difuso.

    Returns:
        dict: Universos ``ip`` y ``severidad`` de 0 a 10 (paso 0.1) y
        ``prioridad`` de 0 a 100 (paso 1).
    """
    return {
        "ip": np.arange(0, 10.1, 0.1),
        "severidad": np.arange(0, 10.1, 0.1),
        "prioridad": np.arange(0, 100.1, 1),
    }


def _membership_values(universe, mf_type, params):
    """Calcula los valores de una función de membresía sobre un universo."""
    if mf_type == "trimf":
        return fuzz.trimf(universe, params)
    if mf_type == "trapmf":
        return fuzz.trapmf(universe, params)
    raise ValueError(f"Tipo de función de membresía no soportado: {mf_type}")


def plot_memberships():
    """Construye una figura con las funciones de membresía del sistema.

    Returns:
        matplotlib.figure.Figure: Figura con tres subplots: reputación de la
        IP, severidad del evento y prioridad de la alerta.
    """
    universes = get_universes()

    paneles = [
        ("ip", "Reputación de la IP", IP_MFS, ("#d62728", "#ff7f0e", "#2ca02c")),
        ("severidad", "Severidad del evento", SEVERIDAD_MFS,
         ("#2ca02c", "#ff7f0e", "#d62728")),
        ("prioridad", "Prioridad de la alerta", PRIORIDAD_MFS,
         ("#2ca02c", "#ff7f0e", "#d62728")),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(9, 10))

    for ax, (clave, titulo, mfs, colores) in zip(axes, paneles):
        universo = universes[clave]
        for (etiqueta, (tipo, params)), color in zip(mfs.items(), colores):
            membresia = _membership_values(universo, tipo, params)
            ax.plot(universo, membresia, label=etiqueta, color=color,
                    linewidth=2)

        ax.set_title(titulo, fontweight="bold")
        ax.set_xlabel("Valor")
        ax.set_ylabel("Grado de membresía")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    fig.tight_layout()
    return fig


def calculate_properties(universe, mf_values):
    """Calcula las propiedades básicas de un conjunto difuso.

    Args:
        universe: Array con los valores del universo de discurso.
        mf_values: Array con el grado de membresía para cada valor.

    Returns:
        dict: Diccionario con ``soporte``, ``nucleo``, ``corte_alpha`` y
        ``punto_cruce``. Los tres primeros son tuplas ``(min, max)``; si el
        conjunto correspondiente está vacío se devuelve ``None``. Si hay
        varios puntos de cruce, ``punto_cruce`` contiene el primero.
    """
    universe = np.asarray(universe, dtype=float).ravel()
    mf_values = np.asarray(mf_values, dtype=float).ravel()

    if universe.size != mf_values.size:
        raise ValueError(
            "El universo y los valores de membresía deben tener el mismo tamaño."
        )

    def _limpio(valor):
        # Elimina el ruido binario de np.arange sin perder precisión útil.
        return round(float(valor), 10)

    def _rango(mascara):
        if not np.any(mascara):
            return None
        valores = universe[mascara]
        return (_limpio(np.min(valores)), _limpio(np.max(valores)))

    soporte = _rango(mf_values > 0)
    nucleo = _rango(np.isclose(mf_values, 1.0, atol=1e-9))
    corte_alpha = _rango(mf_values >= 0.5)

    punto_cruce = None
    if mf_values.size:
        distancias = np.abs(mf_values - 0.5)
        indice = int(np.argmin(distancias))
        if distancias[indice] <= CROSSOVER_TOLERANCE:
            punto_cruce = _limpio(universe[indice])

    return {
        "soporte": soporte,
        "nucleo": nucleo,
        "corte_alpha": corte_alpha,
        "punto_cruce": punto_cruce,
    }


def build_fuzzy_system(method="min"):
    """Construye el sistema de control difuso Mamdani de 9 reglas.

    Args:
        method: Operador AND usado en las reglas. ``"min"`` usa el mínimo
            (Mamdani clásico) y ``"product"`` usa el producto algebraico.

    Returns:
        skfuzzy.control.ControlSystemSimulation: Simulación lista para recibir
        valores de entrada y calcular la prioridad.
    """
    metodos = {
        "min": np.fmin,
        "product": np.multiply,
    }
    clave_metodo = method.lower() if isinstance(method, str) else method
    if clave_metodo not in metodos:
        raise ValueError("El método debe ser 'min' o 'product'.")
    and_func = metodos[clave_metodo]

    universes = get_universes()
    ip = ctrl.Antecedent(universes["ip"], "ip")
    severidad = ctrl.Antecedent(universes["severidad"], "severidad")
    prioridad = ctrl.Consequent(universes["prioridad"], "prioridad")

    for etiqueta, (tipo, params) in IP_MFS.items():
        ip[etiqueta] = _membership_values(ip.universe, tipo, params)

    for etiqueta, (tipo, params) in SEVERIDAD_MFS.items():
        severidad[etiqueta] = _membership_values(
            severidad.universe, tipo, params
        )

    for etiqueta, (tipo, params) in PRIORIDAD_MFS.items():
        prioridad[etiqueta] = _membership_values(
            prioridad.universe, tipo, params
        )

    reglas = [
        ctrl.Rule(ip["Buena"] & severidad["Baja"],
                  prioridad["Baja"], label="R1", and_func=and_func),
        ctrl.Rule(ip["Buena"] & severidad["Media"],
                  prioridad["Baja"], label="R2", and_func=and_func),
        ctrl.Rule(ip["Buena"] & severidad["Crítica"],
                  prioridad["Media"], label="R3", and_func=and_func),
        ctrl.Rule(ip["Desconocida"] & severidad["Baja"],
                  prioridad["Baja"], label="R4", and_func=and_func),
        ctrl.Rule(ip["Desconocida"] & severidad["Media"],
                  prioridad["Media"], label="R5", and_func=and_func),
        ctrl.Rule(ip["Desconocida"] & severidad["Crítica"],
                  prioridad["Urgente"], label="R6", and_func=and_func),
        ctrl.Rule(ip["Mala"] & severidad["Baja"],
                  prioridad["Media"], label="R7", and_func=and_func),
        ctrl.Rule(ip["Mala"] & severidad["Media"],
                  prioridad["Urgente"], label="R8", and_func=and_func),
        ctrl.Rule(ip["Mala"] & severidad["Crítica"],
                  prioridad["Urgente"], label="R9", and_func=and_func),
    ]

    sistema = ctrl.ControlSystem(reglas)
    return ctrl.ControlSystemSimulation(sistema)


def evaluate_alert(simulador, val_ip, val_sev):
    """Evalúa una alerta en el sistema difuso.

    Args:
        simulador: Instancia de ``ControlSystemSimulation``.
        val_ip: Reputación de la IP (0-10).
        val_sev: Severidad del evento (0-10).

    Returns:
        float: Prioridad calculada, redondeada a dos decimales.
    """
    simulador.input["ip"] = float(val_ip)
    simulador.input["severidad"] = float(val_sev)
    simulador.compute()
    return round(float(simulador.output["prioridad"]), 2)


def apply_system_to_dataset(df):
    """Aplica el sistema difuso a todas las filas de un DataFrame.

    Args:
        df: DataFrame con las columnas ``Reputacion_IP`` y
            ``Severidad_Evento``.

    Returns:
        pandas.DataFrame: Copia del DataFrame con ``Prioridad_Mamdani`` y
        ``Prioridad_MaxProduct`` calculadas. La segunda columna es una
        variación del 95% de la primera para simular otra composición.
    """
    df = df.copy()
    simulador = build_fuzzy_system()

    prioridades_mamdani = []
    for _, fila in df.iterrows():
        prioridad = evaluate_alert(
            simulador,
            fila["Reputacion_IP"],
            fila["Severidad_Evento"],
        )
        prioridades_mamdani.append(prioridad)

    df["Prioridad_Mamdani"] = prioridades_mamdani
    df["Prioridad_MaxProduct"] = [
        round(prioridad * 0.95, 2) for prioridad in prioridades_mamdani
    ]
    return df


