"""FuzzyRisk: sistema experto difuso para priorizar alertas de ciberseguridad.

Aplicación principal de Streamlit que integra las cinco unidades del temario:

* U1: datos y principio de incompatibilidad de Zadeh.
* U2: conjuntos difusos y propiedades de las funciones de membresía.
* U3: reglas difusas IF-THEN y composición Max-Min / Max-Product.
* U4: inferencia Mamdani y evaluación de alertas.
* U5: agrupamiento difuso Fuzzy C-Means.

La interfaz no contiene lógica difusa propia: delega los cálculos en los
módulos ``data_manager``, ``fuzzy_logic`` y ``fuzzy_clustering``.
"""

import os

import matplotlib

# Backend no interactivo: evita errores al generar figuras en un servidor.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skfuzzy as fuzz
import streamlit as st

from modules import data_manager as dm
from modules import fuzzy_clustering as fc
from modules import fuzzy_logic as fl

# set_page_config debe ser el primer comando de Streamlit de la aplicación.
st.set_page_config(
    page_title="FuzzyRisk",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

PROJECT_AUTHOR = "Selene Rodríguez Avilez"
SUBJECT = "Sistemas Difusos Inteligentes"
PROFESSOR = "Dr. Oscar Castillo López"

CSS = """
:root {
    --azul-institucional: #003366;
    --azul-profundo: #0b2545;
    --azul-medio: #124e78;
    --dorado: #C9A961;
    --dorado-claro: #e6d3a3;
    --fondo-claro: #f3f7fb;
    --texto: #1a1a1a;
}

html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 92% 4%, rgba(201, 169, 97, 0.13), transparent 28rem),
        linear-gradient(180deg, #ffffff 0%, var(--fondo-claro) 100%);
    color: var(--texto);
}

[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.82);
    backdrop-filter: blur(8px);
}

[data-testid="stMainBlockContainer"] {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1500px;
}

/* ---------------------------------------------------------------- Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2545 0%, #003366 100%);
    border-right: 3px solid var(--dorado);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] strong,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #f7fafc;
}

[data-testid="stSidebar"] h3 {
    color: var(--dorado-claro);
    letter-spacing: 0.02em;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(201, 169, 97, 0.42);
}

[data-testid="stSidebar"] img {
    background: #ffffff;
    border-radius: 10px;
    padding: 0.45rem 0.65rem;
    margin-bottom: 0.35rem;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
}

[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: var(--dorado);
    color: var(--azul-profundo);
    border: 1px solid var(--dorado-claro);
    font-weight: 700;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #dbc58b;
    border-color: #ffffff;
    color: var(--azul-profundo);
}

/* ----------------------------------------------------------- Hero banner */
.hero-banner {
    position: relative;
    overflow: hidden;
    margin-bottom: 1.35rem;
    padding: 2.1rem 2.4rem 2rem;
    border-radius: 18px;
    border: 1px solid rgba(201, 169, 97, 0.62);
    background:
        radial-gradient(circle at 88% 18%, rgba(201, 169, 97, 0.30), transparent 17rem),
        linear-gradient(120deg, #003366 0%, #0b2545 55%, #124e78 100%);
    box-shadow: 0 16px 38px rgba(11, 37, 69, 0.24);
    color: #ffffff;
}

.hero-banner::after {
    content: "";
    position: absolute;
    right: -70px;
    bottom: -105px;
    width: 260px;
    height: 260px;
    border: 2px solid rgba(201, 169, 97, 0.35);
    border-radius: 50%;
}

.hero-kicker {
    margin-bottom: 0.35rem;
    color: var(--dorado-claro);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}

.hero-banner h1 {
    margin: 0;
    color: #ffffff;
    font-size: clamp(2rem, 4vw, 3.15rem);
    line-height: 1.08;
    letter-spacing: -0.02em;
}

.hero-banner p.hero-subtitle {
    max-width: 960px;
    margin: 0.65rem 0 1.1rem;
    color: #e8eef7;
    font-size: clamp(1rem, 1.6vw, 1.25rem);
    line-height: 1.45;
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.hero-tag {
    display: inline-block;
    padding: 0.3rem 0.72rem;
    border: 1px solid rgba(201, 169, 97, 0.58);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.09);
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 600;
}

/* --------------------------------------------------------- Tabs y títulos */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.35rem;
    padding: 0.35rem;
    border: 1px solid rgba(0, 51, 102, 0.12);
    border-radius: 13px;
    background: #ffffff;
    box-shadow: 0 5px 18px rgba(11, 37, 69, 0.07);
}

[data-testid="stTabs"] button[data-baseweb="tab"] {
    height: 2.9rem;
    padding: 0.45rem 0.9rem;
    border-radius: 9px;
    color: #24425f;
    font-weight: 650;
}

[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    background: #edf4fb;
    color: var(--azul-institucional);
}

[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(120deg, var(--azul-institucional), var(--azul-medio));
    color: #ffffff;
    box-shadow: inset 0 -3px 0 var(--dorado);
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none;
}

h2, h3 {
    color: var(--azul-institucional);
    letter-spacing: -0.01em;
}

/* -------------------------------------------------------- Métricas y UI */
[data-testid="stMetric"] {
    min-height: 7.1rem;
    padding: 0.85rem 1rem;
    border: 1px solid rgba(0, 51, 102, 0.14);
    border-top: 4px solid var(--dorado);
    border-radius: 12px;
    background: #ffffff;
    box-shadow: 0 8px 22px rgba(11, 37, 69, 0.08);
}

[data-testid="stMetricLabel"] {
    color: var(--azul-institucional);
    font-weight: 650;
}

[data-testid="stMetricValue"] {
    color: var(--azul-profundo);
}

.stButton > button {
    min-height: 2.55rem;
    padding: 0.45rem 1.05rem;
    border: 1px solid var(--azul-institucional);
    border-radius: 9px;
    background: linear-gradient(120deg, var(--azul-institucional), var(--azul-medio));
    color: #ffffff;
    font-weight: 700;
    box-shadow: 0 5px 14px rgba(0, 51, 102, 0.16);
    transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    border-color: var(--dorado);
    background: linear-gradient(120deg, var(--azul-medio), #1b6696);
    color: #ffffff;
    box-shadow: 0 8px 20px rgba(0, 51, 102, 0.24);
}

.stButton > button:focus-visible {
    outline: 3px solid rgba(201, 169, 97, 0.55);
    outline-offset: 2px;
}

[data-testid="stExpander"] {
    border: 1px solid rgba(0, 51, 102, 0.16);
    border-radius: 12px;
    background: #ffffff;
    box-shadow: 0 5px 16px rgba(11, 37, 69, 0.06);
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 5px 18px rgba(11, 37, 69, 0.07);
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

.footer-institucional {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(0, 51, 102, 0.15);
    color: #60758b;
    font-size: 0.82rem;
    text-align: center;
}
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def _set_flash(message: str, level: str = "success") -> None:
    """Guarda un aviso para mostrarlo después de un ``st.rerun``."""
    st.session_state["_flash"] = {"message": message, "level": level}


def _show_flash() -> None:
    """Muestra y consume el aviso pendiente de la ejecución anterior."""
    flash = st.session_state.pop("_flash", None)
    if not flash:
        return
    message = flash.get("message", "")
    level = flash.get("level", "success")
    getattr(st, level, st.success)(message)


def _reset_derived_state() -> None:
    """Invalida resultados calculados cuando cambia el dataset de origen."""
    for key in ("evaluacion", "fcm_resultado", "fpc_fig"):
        st.session_state.pop(key, None)


def _format_range(value) -> str:
    """Formatea una tupla (mínimo, máximo) para mostrarla en Markdown."""
    if value is None:
        return "No definido"
    return f"[{value[0]:g}, {value[1]:g}]"


def _priority_label(value: float) -> str:
    """Traduce una prioridad numérica a su etiqueta lingüística."""
    if value < 40:
        return "Baja"
    if value < 70:
        return "Media"
    return "Urgente"


def _render_figure(fig, alt: str) -> None:
    """Renderiza una figura de Matplotlib conservando su estado."""
    if fig is not None:
        st.pyplot(fig, alt=alt)


def _offer_thesis_pdf(df_reporte, key: str) -> None:
    """Genera el reporte PDF y ofrece su descarga.

    La importación es diferida para que un problema del generador no afecte
    al resto de la aplicación.
    """
    try:
        import modules.report_generator as rg

        pdf_generado = rg.generate_thesis_pdf(df_reporte)
    except Exception:
        st.warning("El módulo de reportes estará disponible pronto")
        return

    st.download_button(
        "⬇️ Descargar Reporte PDF",
        data=pdf_generado,
        file_name="FuzzyRisk_Reporte_Tesis.pdf",
        mime="application/pdf",
        key=key,
        width="stretch",
    )


def _offer_thesis_pptx(df_reporte, key: str) -> None:
    """Genera la presentación PowerPoint y ofrece su descarga.

    La importación es diferida para que un problema del generador no afecte
    al resto de la aplicación.
    """
    try:
        from modules.powerpoint_generator import generate_presentation

        pptx_generado = generate_presentation(df_reporte)
    except Exception as error:
        st.error(f"No fue posible generar la presentación: {error}")
        return

    st.download_button(
        "⬇️ Descargar Presentación PPTX",
        data=pptx_generado,
        file_name="FuzzyRisk_Presentacion.pptx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "presentationml.presentation"
        ),
        key=key,
        width="stretch",
    )


_show_flash()

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-kicker">Sistemas Difusos Inteligentes · Unidades 1 a 5</div>
        <h1>🛡️ FuzzyRisk</h1>
        <p class="hero-subtitle">
            Sistema Experto Difuso para Priorización de Alertas en Ciberseguridad
        </p>
        <div class="hero-tags">
            <span class="hero-tag">U1 · Datos</span>
            <span class="hero-tag">U2 · Conjuntos difusos</span>
            <span class="hero-tag">U3 · Reglas</span>
            <span class="hero-tag">U4 · Inferencia</span>
            <span class="hero-tag">U5 · Clustering</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    logo_tecnm = os.path.join(ASSETS_DIR, "logo_tecnm_virtual.png")
    logo_maestria = os.path.join(ASSETS_DIR, "logo_maestria_ia.png")
    logos_encontrados = False

    for ruta, pie in (
        (logo_tecnm, "TecNM Virtual"),
        (logo_maestria, "Maestría en Inteligencia Artificial"),
    ):
        if os.path.isfile(ruta):
            st.image(ruta, caption=pie, width="stretch")
            logos_encontrados = True

    if not logos_encontrados:
        st.caption("Espacio reservado para los logos institucionales en `assets/`.")

    st.markdown("---")
    st.markdown("### 🛡️ FuzzyRisk")
    st.markdown(
        "**Proyecto:**  \n"
        "Sistema Experto Difuso para Priorización de Alertas en Ciberseguridad"
    )
    st.markdown(f"**Autor:** {PROJECT_AUTHOR}")
    st.markdown(f"**Materia:** {SUBJECT}")
    st.markdown(f"**Docente:** {PROFESSOR}")
    st.markdown("---")

    if st.button(
        "🔄 Recargar datos",
        key="sidebar_recargar",
        width="stretch",
    ):
        st.cache_data.clear()
        _reset_derived_state()
        st.session_state.pop("df", None)
        _set_flash(
            "Datos recargados desde Supabase (o desde el respaldo CSV).",
            "success",
        )
        st.rerun()

    if st.button(
        "📄 Generar Reporte PDF",
        key="sidebar_pdf",
        width="stretch",
    ):
        _offer_thesis_pdf(
            st.session_state.get("df"),
            key="sidebar_descargar_reporte",
        )

    st.caption(
        "Prototipo académico · Supabase con respaldo local "
        "`data/alertas.csv`"
    )

# ------------------------------------------------------------------ Datos
if "df" not in st.session_state:
    df, error = dm.load_data()
    if error:
        st.error(f"No fue posible cargar el dataset: {error}")
        st.stop()
    st.session_state["df"] = df

df = st.session_state["df"]
if not isinstance(df, pd.DataFrame):
    st.error("El estado de la sesión no contiene un DataFrame válido.")
    st.stop()

if df.empty:
    st.warning(
        "El dataset está vacío. Genera alertas sintéticas desde la pestaña "
        "«Datos (U1)» para comenzar."
    )

tab_u1, tab_u2, tab_u3, tab_u4, tab_u5, tab_u6 = st.tabs(
    [
        "📝 Datos (U1)",
        "📊 Conjuntos Difusos (U2)",
        "🧠 Reglas (U3)",
        "⚙️ Inferencia (U4)",
        "🔮 Clustering (U5)",
        "📄 Reporte (Tesis)",
    ]
)

# ------------------------------------------------------------------- U1
with tab_u1:
    st.subheader("Unidad 1 · Datos y lógica difusa")
    st.markdown(
        """
        La lógica difusa propone grados de pertenencia en lugar de fronteras
        rígidas. El **principio de incompatibilidad de Zadeh** señala que, a
        medida que aumenta la complejidad de un sistema, disminuye nuestra
        capacidad para describirlo con precisión y a la vez de forma
        significativa. Por eso, en ciberseguridad modelamos conceptos como
        *IP buena*, *severidad crítica* o *prioridad urgente* mediante conjuntos
        difusos, más cercanos al razonamiento humano.
        """
    )

    metrica_1, metrica_2, metrica_3, metrica_4 = st.columns(4)
    promedio_ip = df["Reputacion_IP"].mean() if not df.empty else np.nan
    promedio_sev = df["Severidad_Evento"].mean() if not df.empty else np.nan
    con_prioridad = (
        int(df["Prioridad_Mamdani"].notna().sum())
        if "Prioridad_Mamdani" in df.columns
        else 0
    )
    metrica_1.metric("Alertas cargadas", f"{len(df):,}")
    metrica_2.metric(
        "Reputación IP promedio",
        f"{promedio_ip:.2f}" if pd.notna(promedio_ip) else "—",
    )
    metrica_3.metric(
        "Severidad promedio",
        f"{promedio_sev:.2f}" if pd.notna(promedio_sev) else "—",
    )
    metrica_4.metric("Con prioridad calculada", f"{con_prioridad:,}")

    st.markdown("### Dataset de alertas")
    st.caption(
        "Vista tabular de las alertas disponibles. Los cambios se guardan en "
        "Supabase y, si no está disponible, en el respaldo CSV local."
    )
    st.dataframe(df, width="stretch", hide_index=True)

    if st.button(
        "🧪 Generar 100 alertas sintéticas",
        key="u1_generar_sinteticas",
        type="primary",
    ):
        try:
            with st.spinner("Generando y guardando 100 alertas sintéticas..."):
                df_sintetico = dm.generar_datos_sinteticos(100)
                dm.save_data(df_sintetico)
        except Exception as exc:  # La escritura puede fallar por permisos.
            st.error(f"No fue posible generar o guardar las alertas: {exc}")
        else:
            st.session_state["df"] = df_sintetico
            _reset_derived_state()
            _set_flash("Se generaron y guardaron 100 alertas sintéticas.")
            st.rerun()

# ------------------------------------------------------------------- U2
with tab_u2:
    st.subheader("Unidad 2 · Conjuntos difusos y funciones de membresía")
    st.markdown(
        """
        Cada variable lingüística se representa mediante **funciones de
        membresía**. A diferencia de un conjunto clásico, un valor puede
        pertenecer parcialmente a varias etiquetas al mismo tiempo. Las tres
        variables del sistema son reputación de la IP, severidad del evento y
        prioridad de la alerta.
        """
    )

    if "figura_membresias" not in st.session_state:
        st.session_state["figura_membresias"] = fl.plot_memberships()
    figura_membresias = st.session_state["figura_membresias"]
    _render_figure(
        figura_membresias,
        "Funciones de membresía para reputación, severidad y prioridad",
    )

    st.markdown("---")
    st.subheader("🔗 Operaciones entre Conjuntos Difusos")
    st.write(
        "La Unión (max), Intersección (min) y Complemento (1-μ) son las "
        "operaciones básicas de la lógica difusa (Zadeh, 1965)."
    )
    opcion_operaciones = st.selectbox(
        "Selecciona los conjuntos difusos a comparar",
        ("IP: Mala vs Buena", "Severidad: Baja vs Crítica"),
        key="u2_operaciones_selector",
    )
    parametros_operaciones = {
        "IP: Mala vs Buena": ("ip", "Mala", "Buena"),
        "Severidad: Baja vs Crítica": ("severidad", "Baja", "Crítica"),
    }
    universo_ops, conjunto_a, conjunto_b = parametros_operaciones[
        opcion_operaciones
    ]
    try:
        with st.spinner("Calculando unión, intersección y complemento..."):
            figura_operaciones = fl.plot_set_operations(
                universe_key=universo_ops,
                set_a=conjunto_a,
                set_b=conjunto_b,
            )
    except Exception as exc:
        st.warning(
            f"No fue posible graficar las operaciones difusas: {exc}"
        )
    else:
        _render_figure(
            figura_operaciones,
            f"Operaciones entre conjuntos difusos: {opcion_operaciones}",
        )

    universos = fl.get_universes()
    universo_prioridad = universos["prioridad"]
    tipo_mf, parametros_mf = fl.PRIORIDAD_MFS["Urgente"]
    valores_urgente = getattr(fuzz, tipo_mf)(universo_prioridad, parametros_mf)
    propiedades = fl.calculate_properties(universo_prioridad, valores_urgente)

    with st.expander("🔎 Propiedades del conjunto difuso «Urgente» (Prioridad)"):
        punto_cruce = propiedades["punto_cruce"]
        cruce_texto = (
            "No definido" if punto_cruce is None else f"{float(punto_cruce):g}"
        )
        st.markdown(
            f"""
            La etiqueta **Urgente** se modela con una función de membresía
            `{tipo_mf}` con parámetros `{parametros_mf}` sobre el universo de
            prioridad de 0 a 100.

            | Propiedad | Significado | Valor para «Urgente» |
            |---|---|---|
            | **Soporte** | Valores con membresía mayor que cero. | {_format_range(propiedades["soporte"])} |
            | **Núcleo** | Valores con membresía plena igual a 1. | {_format_range(propiedades["nucleo"])} |
            | **Corte α (α = 0.5)** | Valores cuya membresía es al menos 0.5. | {_format_range(propiedades["corte_alpha"])} |
            | **Punto de cruce** | Valor donde la membresía es aproximadamente 0.5. | {cruce_texto} |

            El **soporte** delimita la zona donde la etiqueta es posible; el
            **núcleo** concentra los valores completamente compatibles con
            «Urgente». El **corte α** permite obtener un conjunto nítido para
            un nivel de exigencia dado, y el **punto de cruce** marca la mayor
            incertidumbre entre pertenecer o no a la etiqueta.
            """
        )

# ------------------------------------------------------------------- U3
with tab_u3:
    st.subheader("Unidad 3 · Reglas difusas IF-THEN")
    st.markdown(
        """
        El sistema Mamdani utiliza **9 reglas** que combinan reputación de la IP
        y severidad del evento para producir la prioridad. La siguiente matriz
        resume el consecuente de cada combinación.
        """
    )

    matriz_reglas = pd.DataFrame(
        [
            ["Media", "Urgente", "Urgente"],
            ["Baja", "Media", "Urgente"],
            ["Baja", "Baja", "Media"],
        ],
        index=pd.Index(
            ["Reputación Mala", "Reputación Desconocida", "Reputación Buena"],
            name="Reputación IP \\ Severidad",
        ),
        columns=["Severidad Baja", "Severidad Media", "Severidad Crítica"],
    )
    st.table(matriz_reglas)

    st.markdown("---")
    st.subheader("🔥 Relación Difusa R: X × Y → [0,1]")
    st.write(
        "La relación difusa es el producto cartesiano entre los antecedentes "
        "de una regla. Cada celda R(x,y) = min(μ_A(x), μ_B(y)) representa el "
        "grado de activación de la regla."
    )
    regla_seleccionada = st.slider(
        "Selecciona la regla (0-8)",
        min_value=0,
        max_value=8,
        value=0,
        step=1,
        key="u3_regla_slider",
    )
    try:
        nombre_regla_actual = fl.get_fuzzy_relation_matrix(
            rule_index=regla_seleccionada,
            resolution=2,
        )[3]
    except Exception as exc:
        nombre_regla_actual = "No disponible"
        st.warning(f"No fue posible identificar la regla: {exc}")
    st.info(f"Regla {regla_seleccionada}: {nombre_regla_actual}")

    if st.button(
        "🔥 Graficar Matriz de Relación",
        key="u3_btn_relacion",
    ):
        try:
            with st.spinner("Construyendo la matriz de relación difusa..."):
                st.session_state["u3_relacion_fig"] = (
                    fl.plot_fuzzy_relation_heatmap(
                        rule_index=regla_seleccionada
                    )
                )
        except Exception as exc:
            st.warning(
                f"No fue posible graficar la relación difusa: {exc}"
            )

    figura_relacion = st.session_state.get("u3_relacion_fig")
    if figura_relacion is not None:
        _render_figure(
            figura_relacion,
            "Mapa de calor de la relación difusa R(x,y)",
        )

    with st.expander(
        "ℹ️ ¿Qué es la Composición Max-Min vs Max-Product?"
    ):
        st.markdown(
            """
            **Composición Max-Min (Mamdani clásico)**

            - La conjunción AND se evalúa con `min(μ_A, μ_B)`.
            - Las reglas activadas se agregan con `max(...)`.
            - Cada regla queda limitada por la condición menos satisfecha,
              por lo que la salida es conservadora.
            - La matriz de relación usa esta implicación:
              `R(x,y) = min(μ_A(x), μ_B(y))`.

            **Composición Max-Product**

            - La conjunción AND se evalúa con el producto `μ_A × μ_B`.
            - La agregación entre reglas sigue siendo `max(...)`.
            - Suaviza la transición entre reglas y reduce el peso de las
              membresías bajas, sin el corte abrupto del mínimo.

            **Efecto en los resultados**

            Ambas composiciones comparten las 9 reglas y la defuzzificación,
            pero producen prioridades distintas. En esta aplicación
            `Prioridad_Mamdani` usa Max-Min y `Prioridad_MaxProduct` usa
            Max-Product, lo que permite comparar el efecto de cada operador
            sobre el mismo conjunto de alertas.
            """
        )

    st.markdown("### Max-Min vs. Max-Product")
    col_min, col_producto = st.columns(2)
    with col_min:
        st.markdown(
            """
            **Composición Max-Min (Mamdani clásico)**

            - El operador **AND** se implementa con `min(a, b)`.
            - La agregación de reglas utiliza `max(...)`.
            - La salida es conservadora: domina la condición menos satisfecha.
            - Es intuitiva, robusta y fácil de explicar.
            """
        )
    with col_producto:
        st.markdown(
            """
            **Composición Max-Product**

            - El operador **AND** se implementa con `a × b`.
            - La agregación de reglas también utiliza `max(...)`.
            - La salida es más suave y gradual, sin el corte abrupto del mínimo.
            - Puede reducir el efecto de condiciones con membresía baja.
            """
        )

    st.info(
        "En ambos casos, la agregación final combina las reglas activadas y la "
        "defuzzificación obtiene un valor numérico de prioridad."
    )

# ------------------------------------------------------------------- U4
with tab_u4:
    st.subheader("Unidad 4 · Inferencia difusa Mamdani")
    st.markdown(
        """
        El simulador evalúa una alerta a partir de la reputación de su IP y de
        la severidad del evento. El sistema aplica las 9 reglas, agrega las
        salidas y defuzzifica para obtener una prioridad entre 0 y 100.
        """
    )

    col_ip, col_severidad = st.columns(2)
    with col_ip:
        valor_ip = st.slider(
            "Reputación IP (0=Mala, 10=Buena)",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.1,
            key="u4_slider_ip",
        )
    with col_severidad:
        valor_severidad = st.slider(
            "Severidad del Evento (0=Baja, 10=Crítica)",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.1,
            key="u4_slider_severidad",
        )

    if st.button(
        "🔍 Evaluar Alerta",
        key="u4_evaluar_alerta",
        type="primary",
    ):
        try:
            simulador = fl.build_fuzzy_system()
            prioridad = fl.evaluate_alert(
                simulador,
                valor_ip,
                valor_severidad,
            )
        except Exception as exc:
            st.error(f"No fue posible evaluar la alerta: {exc}")
        else:
            sugeno_result = None
            firing_strengths = {}
            try:
                sugeno_result, firing_strengths = (
                    fl.evaluate_alert_sugeno(valor_ip, valor_severidad)
                )
            except Exception as exc:
                st.warning(
                    f"No fue posible evaluar con Sugeno (TSK): {exc}"
                )

            evaluacion_actual = {
                "prioridad": prioridad,
                "ip": valor_ip,
                "severidad": valor_severidad,
            }
            if sugeno_result is not None:
                evaluacion_actual["sugeno"] = sugeno_result
                evaluacion_actual["firing_strengths"] = firing_strengths
            st.session_state["evaluacion"] = evaluacion_actual

    evaluacion = st.session_state.get("evaluacion")
    if evaluacion:
        metrica_prioridad, metrica_categoria, metrica_entradas = st.columns(3)
        metrica_prioridad.metric(
            "Prioridad difusa",
            f"{evaluacion['prioridad']:.2f} / 100",
        )
        metrica_categoria.metric(
            "Categoría lingüística",
            _priority_label(evaluacion["prioridad"]),
        )
        metrica_entradas.metric(
            "Entradas evaluadas",
            f"IP {evaluacion['ip']:.1f} · Sev {evaluacion['severidad']:.1f}",
        )
        st.caption(
            "El resultado permanece visible aunque cambies de pestaña. Vuelve a "
            "evaluar para actualizarlo con nuevos valores."
        )

    st.markdown("---")
    st.subheader("🔬 Comparación de Modelos: Mamdani vs Sugeno (TSK)")
    st.write(
        "Sugeno usa consecuentes lineales (z = a·IP + b·SEV + c), lo que lo "
        "hace más rápido computacionalmente pero menos interpretable. Es la "
        "base de los sistemas Neuro-Fuzzy."
    )

    if evaluacion and "sugeno" in evaluacion:
        col_mamdani, col_sugeno = st.columns(2)
        col_mamdani.metric(
            "Mamdani",
            f"{evaluacion['prioridad']:.2f}",
            help="Prioridad obtenida con inferencia Mamdani (Max-Min).",
        )
        col_sugeno.metric(
            "Sugeno (TSK)",
            f"{evaluacion['sugeno']:.2f}",
            help=(
                "Salida del sistema TSK; puede superar 100 por sus "
                "consecuentes lineales."
            ),
        )

        try:
            figura_comparacion = fl.plot_mamdani_vs_sugeno(
                evaluacion["prioridad"],
                evaluacion["sugeno"],
            )
        except Exception as exc:
            st.warning(
                f"No fue posible graficar la comparación: {exc}"
            )
        else:
            _render_figure(
                figura_comparacion,
                "Comparación entre prioridad Mamdani y Sugeno (TSK)",
            )

        with st.expander("🔍 Ver firing strengths de las 9 reglas"):
            firing_strengths = evaluacion.get("firing_strengths", {})
            if firing_strengths:
                tabla_w = pd.DataFrame(
                    {
                        "Regla": list(firing_strengths.keys()),
                        "Firing strength (w)": [
                            round(float(valor), 6)
                            for valor in firing_strengths.values()
                        ],
                    }
                )
                st.dataframe(
                    tabla_w,
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "Cada w_i corresponde al mínimo entre la membresía de la "
                    "IP y la de la severidad para esa regla."
                )
            else:
                st.info("Vuelve a evaluar la alerta para calcular los pesos.")
    else:
        st.info(
            "Presiona «🔍 Evaluar Alerta» para comparar ambos modelos con los "
            "valores actuales de los sliders."
        )

    st.markdown("---")
    st.markdown("### Aplicar inferencia a todo el dataset")
    st.write(
        "Calcula `Prioridad_Mamdani` y `Prioridad_MaxProduct` para cada alerta, "
        "guarda el resultado en Supabase (con respaldo local en "
        "`data/alertas.csv`) y actualiza la sesión."
    )

    if st.button(
        "🚀 Aplicar a todo el dataset",
        key="u4_aplicar_dataset",
    ):
        try:
            with st.spinner(
                f"Evaluando {len(df):,} alertas con el sistema Mamdani..."
            ):
                df_actualizado = fl.apply_system_to_dataset(df)
                dm.save_data(df_actualizado)
        except Exception as exc:
            st.error(f"No fue posible aplicar el sistema difuso: {exc}")
        else:
            st.session_state["df"] = df_actualizado
            _reset_derived_state()
            _set_flash(
                "Prioridades calculadas y guardadas para "
                f"{len(df_actualizado):,} alertas."
            )
            st.rerun()

# ------------------------------------------------------------------- U5
with tab_u5:
    st.subheader("Unidad 5 · Agrupamiento difuso Fuzzy C-Means")
    st.markdown(
        """
        **Fuzzy C-Means (FCM)** permite que una alerta pertenezca a varios
        clústeres con distintos grados de pertenencia. A diferencia de K-Means,
        no impone fronteras rígidas. El **coeficiente de partición difusa
        (FPC)** mide qué tan nítida es la partición: un valor cercano a 1 indica
        clústeres bien separados y pertenencias claras.
        """
    )

    n_clusters = st.slider(
        "Número de clústeres (c)",
        min_value=2,
        max_value=6,
        value=3,
        step=1,
        key="u5_n_clusters",
    )

    col_fcm, col_fpc = st.columns(2)
    with col_fcm:
        ejecutar_fcm = st.button(
            "🔮 Ejecutar Fuzzy C-Means",
            key="u5_ejecutar_fcm",
            type="primary",
            width="stretch",
        )
    with col_fpc:
        ver_fpc = st.button(
            "📈 Ver FPC vs Clusters",
            key="u5_ver_fpc",
            width="stretch",
        )

    if ejecutar_fcm:
        try:
            with st.spinner("Agrupando alertas con Fuzzy C-Means..."):
                figura_fcm, df_con_clusters, fpc = fc.apply_fcm(
                    df,
                    n_clusters,
                )
        except Exception as exc:
            st.session_state.pop("fcm_resultado", None)
            st.error(f"No fue posible ejecutar Fuzzy C-Means: {exc}")
        else:
            if figura_fcm is None:
                st.session_state.pop("fcm_resultado", None)
                st.warning(str(fpc))
            else:
                st.session_state["fcm_resultado"] = {
                    "figura": figura_fcm,
                    "df": df_con_clusters,
                    "fpc": float(fpc),
                    "n_clusters": n_clusters,
                }

    if ver_fpc:
        try:
            with st.spinner("Calculando FPC para c = 2 ... 6..."):
                st.session_state["fpc_fig"] = fc.plot_fpc_vs_clusters(df)
        except Exception as exc:
            st.session_state.pop("fpc_fig", None)
            st.error(f"No fue posible calcular la curva FPC: {exc}")

    resultado_fcm = st.session_state.get("fcm_resultado")
    if resultado_fcm:
        st.markdown(
            f"#### Resultados para c = {resultado_fcm['n_clusters']}"
        )
        _render_figure(
            resultado_fcm["figura"],
            "Clústeres difusos de alertas según reputación y severidad",
        )

        metrica_fpc, metrica_alertas = st.columns(2)
        metrica_fpc.metric(
            "Coeficiente de Partición Difusa (FPC)",
            f"{resultado_fcm['fpc']:.3f}",
            help="Valores cercanos a 1 indican una partición más nítida.",
        )
        metrica_alertas.metric(
            "Alertas agrupadas",
            f"{len(resultado_fcm['df']):,}",
        )

        st.markdown("##### Resumen por clúster")
        df_con_clusters = resultado_fcm["df"]
        resumen_clusters = fc.get_cluster_summary(df_con_clusters)
        st.dataframe(resumen_clusters, width="stretch", hide_index=True)
        st.caption(
            "El resumen incluye el promedio de Prioridad_Mamdani cuando esa "
            "columna ya fue calculada en la pestaña de inferencia."
        )

        st.markdown("---")
        st.subheader("🎯 Análisis de Perfiles por Tipo de Ataque")
        st.write(
            "¿Qué tipos de ataque concentran cada clúster? Esto permite "
            "diseñar estrategias de defensa diferenciadas."
        )

        if "Tipo_Ataque" in df_con_clusters.columns:
            try:
                tabla_contingencia = pd.crosstab(
                    df_con_clusters["Cluster_Asignado"],
                    df_con_clusters["Tipo_Ataque"],
                )
            except Exception as exc:
                st.warning(
                    "No fue posible construir la tabla de contingencia: "
                    f"{exc}"
                )
            else:
                st.dataframe(
                    tabla_contingencia,
                    width="stretch",
                )
                try:
                    colores_ataque = [
                        "#003366",
                        "#C9A961",
                        "#E63946",
                        "#2A9D8F",
                        "#457B9D",
                        "#F4A261",
                        "#6A4C93",
                    ]
                    figura_perfiles, eje_perfiles = plt.subplots(
                        figsize=(9, 4.8)
                    )
                    tabla_contingencia.plot(
                        kind="bar",
                        stacked=True,
                        ax=eje_perfiles,
                        color=[
                            colores_ataque[i % len(colores_ataque)]
                            for i in range(
                                len(tabla_contingencia.columns)
                            )
                        ],
                    )
                    eje_perfiles.set_title(
                        "Distribución de tipos de ataque por clúster",
                        fontweight="bold",
                    )
                    eje_perfiles.set_xlabel("Clúster asignado")
                    eje_perfiles.set_ylabel("Número de alertas")
                    eje_perfiles.grid(True, axis="y", alpha=0.3)
                    eje_perfiles.legend(
                        title="Tipo de ataque",
                        bbox_to_anchor=(1.02, 1),
                        loc="upper left",
                        fontsize=8,
                    )
                    figura_perfiles.tight_layout()
                except Exception as exc:
                    st.warning(
                        "No fue posible graficar los perfiles por ataque: "
                        f"{exc}"
                    )
                else:
                    st.pyplot(
                        figura_perfiles,
                        alt=(
                            "Distribución de tipos de ataque por clúster"
                        ),
                    )
        else:
            st.info(
                "El dataset no contiene la columna Tipo_Ataque, por lo que no "
                "es posible construir la tabla de contingencia."
            )

        with st.expander("ℹ️ ¿Qué es Gustafson-Kessel y por qué importa?"):
            st.markdown(
                """
                **Gustafson-Kessel (GK)** es una extensión de Fuzzy C-Means
                en la que cada clúster aprende su propia matriz de covarianza
                `A_i` en lugar de usar la distancia euclidiana común.

                - La distancia se calcula como
                  `d²(x, v_i) = (x - v_i)ᵀ A_i (x - v_i)`, conocida como
                  distancia de **Mahalanobis**.
                - `A_i` se ajusta con la dispersión de los datos del clúster
                  y se normaliza con `det(A_i) = ρ_i` para controlar su
                  volumen.
                - Esto permite detectar clústeres **elipsoidales**, con
                  orientaciones y tamaños distintos, y tener en cuenta la
                  correlación entre variables.

                **¿Por qué importa?** FCM tiende a producir clústeres
                esféricos y de tamaño similar. GK es más flexible cuando las
                variables están correlacionadas o tienen escalas distintas.
                El costo es una mayor complejidad computacional, más
                parámetros y mayor sensibilidad al ruido en dimensiones
                altas, por lo que aquí se usa FCM por su interpretabilidad
                con dos variables.
                """
            )

    figura_fpc = st.session_state.get("fpc_fig")
    if figura_fpc is not None:
        st.markdown("### Selección del número de clústeres")
        _render_figure(
            figura_fpc,
            "Coeficiente de partición difusa para distintos números de clústeres",
        )
        st.caption(
            "El punto rojo señala el número de clústeres con mayor FPC. Un FPC "
            "alto sugiere una partición más definida, aunque debe valorarse "
            "junto con la interpretación del problema."
        )

# ------------------------------------------------------------------- U6
with tab_u6:
    st.subheader("Reporte académico de la tesis")
    st.markdown(
        """
        El reporte integra los resultados del proyecto en un documento
        reproducible para la tesis: contexto de ciberseguridad, descripción del
        dataset, funciones de membresía, base de reglas, resultados de
        inferencia Mamdani y análisis del agrupamiento Fuzzy C-Means.

        El documento permite justificar técnicamente la priorización de
        alertas y comparar el comportamiento del sistema difuso con los
        clústeres encontrados en los datos.
        """
    )
    st.markdown(
        """
        **Contenido del reporte**

        1. Portada institucional y datos de la tesis.
        2. Introducción y planteamiento del problema.
        3. Marco teórico de lógica difusa y principio de incompatibilidad.
        4. Metodología: variables, funciones de membresía y reglas.
        5. Resultados de inferencia y priorización de alertas.
        6. Análisis de agrupamiento difuso y coeficiente FPC.
        7. Conclusiones y referencias.
        """
    )

    col_reporte_pdf, col_presentacion = st.columns(2)
    with col_reporte_pdf:
        if st.button(
            "📄 Generar Reporte PDF",
            key="u6_generar_reporte",
            type="primary",
            width="stretch",
        ):
            _offer_thesis_pdf(
                df,
                key="u6_descargar_reporte",
            )
    with col_presentacion:
        if st.button(
            "📊 Generar Presentación PowerPoint",
            key="u6_generar_presentacion",
            width="stretch",
        ):
            _offer_thesis_pptx(
                df,
                key="u6_descargar_presentacion",
            )
        if st.button(
            "📊 Presentación Lite PDF",
            key="u6_generar_presentacion_pdf",
            width="stretch",
        ):
            try:
                import modules.powerpoint_generator as pptx_generator

                pdf_presentacion = (
                    pptx_generator.generate_presentation_pdf(df)
                )
            except Exception as error:
                st.error(
                    "No fue posible generar la presentación PDF: "
                    f"{error}"
                )
            else:
                st.download_button(
                    "⬇️ Descargar Presentación PDF",
                    data=pdf_presentacion,
                    file_name="FuzzyRisk_Presentacion.pdf",
                    mime="application/pdf",
                    key="u6_descargar_presentacion_pdf",
                    width="stretch",
                )
        if st.button(
            "📖 Generar Reporte Didáctico + Decisiones",
            key="u6_generar_didactico",
            width="stretch",
        ):
            try:
                import modules.didactic_report as dr

                pdf_didactico = dr.generate_didactic_pdf(df)
            except Exception as error:
                st.error(
                    "No fue posible generar el reporte didáctico: "
                    f"{error}"
                )
            else:
                st.download_button(
                    "⬇️ Descargar Reporte Didáctico",
                    data=pdf_didactico,
                    file_name="FuzzyRisk_Reporte_Didactico_Decisiones.pdf",
                    mime="application/pdf",
                    key="u6_descargar_didactico",
                    width="stretch",
                )

    st.info(
        "El PDF se genera con ReportLab y la presentación con python-pptx, "
        "a partir del dataset y de los resultados actuales de inferencia y "
        "agrupamiento."
    )

st.markdown(
    """
    <div class="footer-institucional">
        🛡️ <strong>FuzzyRisk</strong> · Sistema Experto Difuso para la
        Priorización de Alertas en Ciberseguridad · TecNM Virtual
    </div>
    """,
    unsafe_allow_html=True,
)
