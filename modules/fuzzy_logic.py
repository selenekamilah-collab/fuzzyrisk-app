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
        ``Prioridad_MaxProduct`` calculadas. La primera usa la composición
        Max-Min y la segunda la composición Max-Product del mismo sistema
        de 9 reglas.
    """
    df = df.copy()
    simulador_mamdani = build_fuzzy_system(method="min")
    simulador_producto = build_fuzzy_system(method="product")

    prioridades_mamdani = []
    prioridades_producto = []
    for _, fila in df.iterrows():
        val_ip = fila["Reputacion_IP"]
        val_sev = fila["Severidad_Evento"]
        prioridades_mamdani.append(
            evaluate_alert(simulador_mamdani, val_ip, val_sev)
        )
        prioridades_producto.append(
            evaluate_alert(simulador_producto, val_ip, val_sev)
        )

    df["Prioridad_Mamdani"] = prioridades_mamdani
    df["Prioridad_MaxProduct"] = prioridades_producto
    return df


def _get_rule_definitions():
    """Devuelve las nueve reglas como pares lingüísticos (IP, severidad).

    El índice de cada elemento corresponde al número de regla empleado por
    ``get_fuzzy_relation_matrix``, ``plot_fuzzy_relation_heatmap`` y
    ``evaluate_alert_sugeno``.

    Returns:
        list: Tuplas ``(etiqueta_ip, etiqueta_severidad)`` ordenadas como
        Buena/Desconocida/Mala por Baja/Media/Crítica.
    """
    return [
        ("Buena", "Baja"),
        ("Buena", "Media"),
        ("Buena", "Crítica"),
        ("Desconocida", "Baja"),
        ("Desconocida", "Media"),
        ("Desconocida", "Crítica"),
        ("Mala", "Baja"),
        ("Mala", "Media"),
        ("Mala", "Crítica"),
    ]


def _validate_rule_index(rule_index):
    """Valida que ``rule_index`` sea un entero entre 0 y 8."""
    if isinstance(rule_index, bool) or not isinstance(
        rule_index, (int, np.integer)
    ):
        raise ValueError("rule_index debe ser un entero entre 0 y 8.")
    indice = int(rule_index)
    if not 0 <= indice <= 8:
        raise ValueError("rule_index debe ser un entero entre 0 y 8.")
    return indice


def plot_set_operations(universe_key="ip", set_a="Mala", set_b="Buena"):
    """Grafica las operaciones básicas entre dos conjuntos difusos.

    Args:
        universe_key: Universo de discurso: ``"ip"``, ``"severidad"`` o
            ``"prioridad"``.
        set_a: Etiqueta lingüística del conjunto A en ese universo.
        set_b: Etiqueta lingüística del conjunto B en ese universo.

    Returns:
        matplotlib.figure.Figure: Figura de 2 x 2 con las membresías de A
        y B, la unión (máximo), la intersección (mínimo) y el complemento
        de A (``1 - mu_A``).
    """
    universos = get_universes()
    definiciones = {
        "ip": ("Reputación de la IP", IP_MFS),
        "severidad": ("Severidad del evento", SEVERIDAD_MFS),
        "prioridad": ("Prioridad de la alerta", PRIORIDAD_MFS),
    }
    if universe_key not in definiciones:
        raise ValueError(
            "universe_key debe ser 'ip', 'severidad' o 'prioridad'."
        )

    nombre_universo, mfs = definiciones[universe_key]
    for etiqueta in (set_a, set_b):
        if etiqueta not in mfs:
            disponibles = ", ".join(mfs)
            raise ValueError(
                f"El conjunto '{etiqueta}' no existe en el universo "
                f"'{universe_key}'. Disponibles: {disponibles}."
            )

    universo = universos[universe_key]
    tipo_a, params_a = mfs[set_a]
    tipo_b, params_b = mfs[set_b]
    mu_a = _membership_values(universo, tipo_a, params_a)
    mu_b = _membership_values(universo, tipo_b, params_b)

    union = np.fmax(mu_a, mu_b)
    interseccion = np.fmin(mu_a, mu_b)
    complemento = 1.0 - mu_a

    azul = "#003366"
    dorado = "#C9A961"
    rojo = "#E63946"
    verde = "#2A9D8F"

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ax_base, ax_union, ax_interseccion, ax_complemento = axes.ravel()

    ax_base.plot(universo, mu_a, color=azul, linewidth=2,
                 label=f"A: {set_a}")
    ax_base.fill_between(universo, mu_a, color=azul, alpha=0.15)
    ax_base.plot(universo, mu_b, color=dorado, linewidth=2,
                 label=f"B: {set_b}")
    ax_base.fill_between(universo, mu_b, color=dorado, alpha=0.15)
    ax_base.set_title(
        f"Conjuntos base · {nombre_universo}", fontweight="bold"
    )

    ax_union.plot(universo, union, color=rojo, linewidth=2,
                  label="A ∪ B = max(μA, μB)")
    ax_union.fill_between(universo, union, color=rojo, alpha=0.20)
    ax_union.set_title("Unión (máximo)", fontweight="bold")

    ax_interseccion.plot(universo, interseccion, color=verde,
                         linewidth=2, label="A ∩ B = min(μA, μB)")
    ax_interseccion.fill_between(universo, interseccion, color=verde,
                                 alpha=0.20)
    ax_interseccion.set_title("Intersección (mínimo)", fontweight="bold")

    ax_complemento.plot(universo, complemento, color=azul, linewidth=2,
                        linestyle="--", label="¬A = 1 − μA")
    ax_complemento.fill_between(universo, complemento, color=azul,
                                alpha=0.15)
    ax_complemento.set_title("Complemento de A", fontweight="bold")

    for ax in axes.ravel():
        ax.set_xlabel("Valor")
        ax.set_ylabel("Grado de membresía")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    fig.suptitle(
        f"Operaciones difusas sobre {nombre_universo}",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def get_fuzzy_relation_matrix(rule_index=0, resolution=10):
    """Calcula la matriz de relación difusa R: X x Y -> [0, 1].

    La relación se construye con la implicación de Mamdani
    ``R[x, y] = min(mu_A(x), mu_B(y))``, donde ``A`` es el conjunto
    antecedente de la reputación de la IP y ``B`` el de la severidad para
    la regla solicitada.

    Args:
        rule_index: Índice de la regla (0-8) en el orden de
            ``_get_rule_definitions``.
        resolution: Número de puntos por eje de la malla (mínimo 2).

    Returns:
        tuple: ``(X_mesh, Y_mesh, R_matrix, rule_name_str)`` con las mallas
        de reputación de la IP (X) y severidad (Y), la matriz de relación
        y el nombre legible de la regla, por ejemplo
        ``"IF IP es Mala AND Severidad es Crítica"``.
    """
    indice = _validate_rule_index(rule_index)
    if isinstance(resolution, bool) or not isinstance(
        resolution, (int, np.integer)
    ):
        raise ValueError("resolution debe ser un entero mayor o igual a 2.")
    resolucion = int(resolution)
    if resolucion < 2:
        raise ValueError("resolution debe ser un entero mayor o igual a 2.")

    etiqueta_ip, etiqueta_sev = _get_rule_definitions()[indice]
    puntos = np.linspace(0.0, 10.0, resolucion)
    X_mesh, Y_mesh = np.meshgrid(puntos, puntos, indexing="xy")

    tipo_ip, params_ip = IP_MFS[etiqueta_ip]
    tipo_sev, params_sev = SEVERIDAD_MFS[etiqueta_sev]
    mu_ip = _membership_values(
        X_mesh.ravel(), tipo_ip, params_ip
    ).reshape(X_mesh.shape)
    mu_sev = _membership_values(
        Y_mesh.ravel(), tipo_sev, params_sev
    ).reshape(Y_mesh.shape)
    matriz_r = np.fmin(mu_ip, mu_sev)

    nombre_regla = (
        f"IF IP es {etiqueta_ip} AND Severidad es {etiqueta_sev}"
    )
    return X_mesh, Y_mesh, matriz_r, nombre_regla


def plot_fuzzy_relation_heatmap(rule_index=0):
    """Grafica la matriz de relación difusa de una regla como mapa de calor.

    Args:
        rule_index: Índice de la regla (0-8).

    Returns:
        matplotlib.figure.Figure: Figura con la matriz R y su barra de
        colores titulada "Grado de pertenencia R(x,y)".
    """
    X_mesh, Y_mesh, matriz_r, nombre_regla = get_fuzzy_relation_matrix(
        rule_index=rule_index
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    imagen = ax.imshow(
        matriz_r,
        cmap="Blues",
        origin="lower",
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        extent=[
            float(X_mesh.min()),
            float(X_mesh.max()),
            float(Y_mesh.min()),
            float(Y_mesh.max()),
        ],
    )
    barra = fig.colorbar(imagen, ax=ax)
    barra.set_label("Grado de pertenencia R(x,y)")

    ax.set_xlabel("Reputación de la IP (X)")
    ax.set_ylabel("Severidad del evento (Y)")
    ax.set_title(
        f"Relación Difusa: {nombre_regla}",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def evaluate_alert_sugeno(val_ip, val_sev):
    """Evalúa una alerta con un sistema de inferencia Sugeno (TSK).

    Cada regla comparte la partición lingüística del antecedente con el
    sistema Mamdani, pero su consecuente es una función lineal
    ``z = a * IP + b * SEV + c``. El firing strength se obtiene con
    ``min(mu_IP, mu_SEV)`` mediante ``skfuzzy.interp_membership`` y la
    salida final es el promedio ponderado
    ``sum(w_i * z_i) / sum(w_i)``.

    Args:
        val_ip: Reputación de la IP (0-10).
        val_sev: Severidad del evento (0-10).

    Returns:
        tuple: ``(output, dict_w)`` donde ``output`` es la prioridad
        difusa redondeada a dos decimales y ``dict_w`` asocia las claves
        ``"R1"`` a ``"R9"`` con el firing strength de cada regla. La salida
        no se recorta a 100, por lo que combinaciones extremas pueden
        superar ese valor.

    Raises:
        ValueError: Si alguna entrada no es numérica o está fuera de 0-10.
    """
    val_ip = float(val_ip)
    val_sev = float(val_sev)
    if not np.isfinite(val_ip) or not np.isfinite(val_sev):
        raise ValueError("Los valores de entrada deben ser numéricos.")
    if not 0.0 <= val_ip <= 10.0 or not 0.0 <= val_sev <= 10.0:
        raise ValueError("Las entradas deben estar entre 0 y 10.")

    universos = get_universes()
    universo_ip = universos["ip"]
    universo_sev = universos["severidad"]

    # Coeficientes (a, b, c) de los consecuentes lineales z = a*IP + b*SEV + c.
    consecuentes = [
        (5.0, 2.0, 10.0),
        (4.0, 3.0, 15.0),
        (3.0, 5.0, 20.0),
        (4.0, 3.0, 15.0),
        (3.0, 4.0, 25.0),
        (2.0, 5.0, 30.0),
        (3.0, 4.0, 20.0),
        (2.0, 6.0, 30.0),
        (1.0, 8.0, 40.0),
    ]

    dict_w = {}
    numerador = 0.0
    denominador = 0.0

    for indice, (etiqueta_ip, etiqueta_sev) in enumerate(
        _get_rule_definitions()
    ):
        tipo_ip, params_ip = IP_MFS[etiqueta_ip]
        tipo_sev, params_sev = SEVERIDAD_MFS[etiqueta_sev]

        mf_ip = _membership_values(universo_ip, tipo_ip, params_ip)
        mf_sev = _membership_values(universo_sev, tipo_sev, params_sev)

        mu_ip = fuzz.interp_membership(universo_ip, mf_ip, val_ip)
        mu_sev = fuzz.interp_membership(universo_sev, mf_sev, val_sev)
        firing = float(np.fmin(mu_ip, mu_sev))

        a, b, c = consecuentes[indice]
        z = a * val_ip + b * val_sev + c

        dict_w[f"R{indice + 1}"] = firing
        numerador += firing * z
        denominador += firing

    salida = 0.0 if denominador == 0 else numerador / denominador
    return round(float(salida), 2), dict_w


def plot_mamdani_vs_sugeno(mamdani_result, sugeno_result):
    """Compara en barras simples la salida Mamdani con la de Sugeno (TSK).

    Args:
        mamdani_result: Valor o colección de prioridades Mamdani. Si es
            una colección se compara su promedio.
        sugeno_result: Valor o colección de prioridades Sugeno.

    Returns:
        matplotlib.figure.Figure: Figura de barras con la comparación.
    """
    valores_mamdani = np.asarray(mamdani_result, dtype=float).ravel()
    valores_sugeno = np.asarray(sugeno_result, dtype=float).ravel()

    if valores_mamdani.size == 0 or valores_sugeno.size == 0:
        raise ValueError("Ambos resultados deben contener al menos un valor.")
    if not np.all(np.isfinite(valores_mamdani)):
        raise ValueError("El resultado Mamdani contiene valores inválidos.")
    if not np.all(np.isfinite(valores_sugeno)):
        raise ValueError("El resultado Sugeno contiene valores inválidos.")

    mamdani = float(np.mean(valores_mamdani))
    sugeno = float(np.mean(valores_sugeno))

    azul = "#003366"
    dorado = "#C9A961"

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    etiquetas = ["Mamdani (Max-Min)", "Sugeno (TSK)"]
    barras = ax.bar(
        etiquetas,
        [mamdani, sugeno],
        color=[azul, dorado],
        width=0.55,
        edgecolor="white",
    )

    for barra, valor in zip(barras, (mamdani, sugeno)):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height(),
            f"{valor:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylabel("Prioridad difusa")
    ax.set_title(
        "Comparación: Mamdani vs Sugeno (TSK)",
        fontweight="bold",
    )
    limite = max(100.0, mamdani, sugeno)
    ax.set_ylim(0, limite * 1.12)
    ax.grid(True, axis="y", alpha=0.3)
    if valores_mamdani.size > 1 or valores_sugeno.size > 1:
        ax.set_xlabel("Promedio de los valores recibidos")
    fig.tight_layout()
    return fig


