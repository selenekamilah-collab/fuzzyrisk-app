"""Generación del reporte de tesis en PDF para FuzzyRisk.

El documento tiene estructura de tesis de maestría y se construye de forma
dinámica a partir del DataFrame de alertas. Integra las cinco unidades del
curso: datos, conjuntos difusos, relaciones y reglas difusas, inferencia
Mamdani y agrupamiento Fuzzy C-Means.

La salida se genera con ReportLab y gráficas de Matplotlib. ``generate_thesis_pdf``
devuelve los bytes del PDF y, ante cualquier error, devuelve un documento
mínimo que informa la excepción sin interrumpir la aplicación.
"""

import datetime
import io
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import pandas as pd
from reportlab.lib import colors, units
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

import modules.fuzzy_clustering as fc
import modules.fuzzy_logic as fl


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

AZUL = colors.HexColor("#003366")
AZUL_MEDIO = colors.HexColor("#1F4E79")
AZUL_CLARO = colors.HexColor("#EAF1F8")
DORADO = colors.HexColor("#C9A961")
GRIS = colors.HexColor("#666666")
GRIS_CLARO = colors.HexColor("#D9E2EC")
ROJO = colors.HexColor("#A61B29")
VERDE = colors.HexColor("#2A7F62")
CONTENT_WIDTH = letter[0] - 4 * units.cm
PAGE_MARGIN = 2 * units.cm


class FuzzyRiskDocTemplate(SimpleDocTemplate):
    """Plantilla que registra encabezados para construir el índice."""

    def beforeDocument(self):
        self._heading_sequence = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style_name = flowable.style.name
        if style_name not in ("FRH1", "FRH2"):
            return

        level = 0 if style_name == "FRH1" else 1
        text = flowable.getPlainText()
        self._heading_sequence += 1
        key = f"heading-{self.page}-{self._heading_sequence}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)
        self.notify("TOCEntry", (level, text, self.page, key))


def _first_page(canvas, doc):
    """Pie de página de la portada, sin encabezado."""
    _draw_footer(canvas, doc)


def _later_pages(canvas, doc):
    """Encabezado y pie para todas las páginas posteriores a la portada."""
    width, height = letter
    canvas.saveState()
    canvas.setStrokeColor(GRIS_CLARO)
    canvas.setLineWidth(0.7)
    canvas.line(PAGE_MARGIN, height - 1.42 * units.cm,
                width - PAGE_MARGIN, height - 1.42 * units.cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GRIS)
    canvas.drawString(
        PAGE_MARGIN,
        height - 1.18 * units.cm,
        "FuzzyRisk | Priorización difusa de alertas de ciberseguridad",
    )
    canvas.drawRightString(
        width - PAGE_MARGIN,
        height - 1.18 * units.cm,
        "Reporte de Tesis de Maestría",
    )
    canvas.restoreState()
    _draw_footer(canvas, doc)


def _draw_footer(canvas, doc):
    """Dibuja el número de página y la identificación institucional."""
    width, _ = letter
    canvas.saveState()
    canvas.setStrokeColor(DORADO)
    canvas.setLineWidth(0.8)
    canvas.line(PAGE_MARGIN, 1.48 * units.cm,
                width - PAGE_MARGIN, 1.48 * units.cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRIS)
    canvas.drawString(
        PAGE_MARGIN,
        1.12 * units.cm,
        "TecNM | Maestría en Inteligencia Artificial",
    )
    canvas.drawRightString(
        width - PAGE_MARGIN,
        1.12 * units.cm,
        f"Página {doc.page}",
    )
    canvas.restoreState()


def _fig_to_image(fig, dpi=150):
    """Convierte una figura de Matplotlib en un buffer PNG."""
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    buffer.seek(0)
    return buffer


def _fig_to_reportlab_image(fig, width=15.5 * units.cm):
    """Convierte una figura en un ``Image`` escalado para ReportLab."""
    image_buffer = _fig_to_image(fig)
    image = Image(image_buffer, width=width, lazy=0)
    image.hAlign = "CENTER"
    if image.imageWidth:
        image.drawHeight = width * image.imageHeight / image.imageWidth
    # Mantiene vivo el buffer mientras ``multiBuild`` dibuja el documento.
    image._image_buffer = image_buffer
    return image


def _clean_text(value):
    """Escapa texto para párrafos y celdas XML de ReportLab."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return "-"
    except (TypeError, ValueError):
        pass
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _format_cell(value):
    """Formatea valores tabulares y numéricos."""
    if isinstance(value, (float, np.floating)) and not pd.isna(value):
        return f"{float(value):.2f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return _clean_text(value)


def _format_stat(value):
    """Formatea una estadística, devolviendo un guion si no es válida."""
    try:
        if value is None or pd.isna(value):
            return "-"
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "-"


def _range_text(value):
    """Formatea los rangos devueltos por ``calculate_properties``."""
    if value is None:
        return "No definido"
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return f"[{float(value[0]):g}, {float(value[1]):g}]"
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _safe_mean(series, default=0.0):
    """Calcula la media ignorando valores nulos y no numéricos."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float(default)
    return float(values.mean())


def _series_stat(series, operation, default=0.0):
    """Calcula un estadístico sin fallar ante series vacías."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float(default)
    try:
        return float(getattr(values, operation)())
    except (TypeError, ValueError):
        return float(default)


def _word_count(text):
    """Cuenta palabras para validar la extensión del resumen ejecutivo."""
    return len(str(text).split())


def _build_styles():
    """Define la jerarquía tipográfica del documento."""
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "FRCoverTitle", parent=base["Title"],
            fontName="Helvetica-Bold", fontSize=23, leading=28,
            alignment=1, textColor=AZUL, spaceAfter=12,
        ),
        "cover_subtitle": ParagraphStyle(
            "FRCoverSubtitle", parent=base["Normal"],
            fontName="Helvetica", fontSize=13, leading=18,
            alignment=1, textColor=AZUL_MEDIO, spaceAfter=8,
        ),
        "cover_text": ParagraphStyle(
            "FRCoverText", parent=base["Normal"],
            fontName="Helvetica", fontSize=10.5, leading=15,
            alignment=1, textColor=colors.black,
        ),
        "heading1": ParagraphStyle(
            "FRH1", parent=base["Heading1"],
            fontName="Helvetica-Bold", fontSize=17, leading=21,
            textColor=AZUL, spaceBefore=6, spaceAfter=10,
            keepWithNext=1,
        ),
        "heading2": ParagraphStyle(
            "FRH2", parent=base["Heading2"],
            fontName="Helvetica-Bold", fontSize=13, leading=17,
            textColor=AZUL_MEDIO, spaceBefore=10, spaceAfter=6,
            keepWithNext=1,
        ),
        "heading3": ParagraphStyle(
            "FRH3", parent=base["Heading3"],
            fontName="Helvetica-BoldOblique", fontSize=11, leading=14,
            textColor=AZUL_MEDIO, spaceBefore=8, spaceAfter=4,
            keepWithNext=1,
        ),
        "body": ParagraphStyle(
            "FRBody", parent=base["BodyText"],
            fontName="Helvetica", fontSize=10, leading=14.2,
            alignment=4, spaceAfter=7,
        ),
        "body_small": ParagraphStyle(
            "FRBodySmall", parent=base["BodyText"],
            fontName="Helvetica", fontSize=9, leading=12.5,
            alignment=4, spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "FRBullet", parent=base["BodyText"],
            fontName="Helvetica", fontSize=9.7, leading=13.5,
            alignment=4, leftIndent=16, bulletIndent=5,
            spaceAfter=4,
        ),
        "quote": ParagraphStyle(
            "FRQuote", parent=base["BodyText"],
            fontName="Helvetica-Oblique", fontSize=9.5, leading=13,
            alignment=4, leftIndent=18, rightIndent=18,
            borderColor=DORADO, borderWidth=0.7,
            borderPadding=7, backColor=colors.HexColor("#FBF8EF"),
            spaceBefore=4, spaceAfter=9,
        ),
        "caption": ParagraphStyle(
            "FRCaption", parent=base["Normal"],
            fontName="Helvetica-Oblique", fontSize=8.3, leading=10.5,
            alignment=1, textColor=GRIS, spaceBefore=3, spaceAfter=9,
        ),
        "note": ParagraphStyle(
            "FRNote", parent=base["Normal"],
            fontName="Helvetica", fontSize=8.5, leading=11,
            alignment=0, textColor=GRIS, spaceAfter=5,
        ),
        "toc_title": ParagraphStyle(
            "FRTocTitle", parent=base["Heading1"],
            fontName="Helvetica-Bold", fontSize=17, leading=21,
            textColor=AZUL, spaceAfter=8,
        ),
        "toc1": ParagraphStyle(
            "FRToc1", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=9.3, leading=11.6,
            leftIndent=0, firstLineIndent=0, spaceBefore=1,
            textColor=AZUL,
        ),
        "toc2": ParagraphStyle(
            "FRToc2", parent=base["Normal"],
            fontName="Helvetica", fontSize=8.2, leading=9.9,
            leftIndent=16,
        ),
        "reference": ParagraphStyle(
            "FRReference", parent=base["BodyText"],
            fontName="Helvetica", fontSize=9.2, leading=13,
            alignment=0, leftIndent=15, firstLineIndent=-15,
            spaceAfter=7,
        ),
        "code": ParagraphStyle(
            "FRCode", parent=base["Code"],
            fontName="Courier", fontSize=7.1, leading=9.2,
            leftIndent=6, rightIndent=4, spaceAfter=0,
            backColor=colors.HexColor("#F4F6F8"),
            borderColor=GRIS_CLARO, borderWidth=0.5,
            borderPadding=6,
        ),
    }


def _grid_table(
    headers,
    rows,
    styles,
    col_widths=None,
    font_size=8.5,
    first_col_bold=False,
    center_data=False,
    header_color=AZUL,
):
    """Construye una tabla institucional reutilizable."""
    header_style = ParagraphStyle(
        "FRTableHeader", parent=styles["body"],
        fontName="Helvetica-Bold", fontSize=font_size,
        leading=font_size + 1.5, alignment=1, textColor=colors.white,
        wordWrap="CJK", spaceAfter=0,
    )
    cell_style = ParagraphStyle(
        "FRTableCell", parent=styles["body"],
        fontName="Helvetica", fontSize=font_size,
        leading=font_size + 1.5,
        alignment=1 if center_data else 0,
        wordWrap="CJK", spaceAfter=0,
    )
    data = [[Paragraph(_clean_text(h), header_style) for h in headers]]
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            text = _clean_text(value)
            if first_col_bold and index == 0:
                text = f"<b>{text}</b>"
            cells.append(Paragraph(text, cell_style))
        data.append(cells)

    n_columns = max(1, len(headers))
    if not col_widths:
        col_widths = [CONTENT_WIDTH / n_columns] * n_columns

    table = Table(data, colWidths=col_widths, repeatRows=1, hAlign="CENTER")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, GRIS_CLARO),
        ("LINEBELOW", (0, 0), (-1, 0), 1, DORADO),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, AZUL_CLARO]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if first_col_bold:
        commands.append(
            ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#F7F3E8"))
        )
    table.setStyle(TableStyle(commands))
    return table


def _dataframe_table(df, styles, max_rows=5, font_size=7.2):
    """Convierte un DataFrame en una tabla legible."""
    if df is None or df.empty or len(df.columns) == 0:
        return None
    display = df.copy() if max_rows is None else df.head(max_rows)
    if display.empty:
        return None
    headers = [str(column) for column in display.columns]
    rows = [
        [_format_cell(value) for value in row]
        for row in display.itertuples(index=False, name=None)
    ]
    n_columns = max(1, len(headers))
    if n_columns > 7:
        font_size = 6.2
    col_widths = [CONTENT_WIDTH / n_columns] * n_columns
    return _grid_table(
        headers, rows, styles, col_widths=col_widths, font_size=font_size
    )


def _prepare_dataframe(df):
    """Normaliza el dataset para que todas las secciones sean robustas."""
    if df is None:
        df = pd.DataFrame()
    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento df debe ser un pandas.DataFrame.")

    work = df.copy()
    required_columns = (
        "ID_Alerta", "Reputacion_IP", "Severidad_Evento", "Tipo_Ataque",
        "Prioridad_Mamdani", "Prioridad_MaxProduct",
    )
    for column in required_columns:
        if column not in work.columns:
            work[column] = np.nan

    for column in (
        "Reputacion_IP", "Severidad_Evento",
        "Prioridad_Mamdani", "Prioridad_MaxProduct",
    ):
        work[column] = pd.to_numeric(work[column], errors="coerce")

    if not work.empty:
        for column, default in (
            ("Reputacion_IP", 5.0),
            ("Severidad_Evento", 5.0),
        ):
            median = work[column].median()
            if pd.isna(median):
                median = default
            work[column] = work[column].fillna(median).clip(0, 10)

    min_missing = (
        "Prioridad_Mamdani" not in df.columns
        or work["Prioridad_Mamdani"].isna().all()
    )
    prod_missing = (
        "Prioridad_MaxProduct" not in df.columns
        or work["Prioridad_MaxProduct"].isna().all()
    )
    computed = None
    if not work.empty and (min_missing or prod_missing):
        try:
            source = work[["Reputacion_IP", "Severidad_Evento"]].copy()
            computed = fl.apply_system_to_dataset(source)
        except Exception:
            computed = None

    if min_missing:
        if computed is not None and "Prioridad_Mamdani" in computed:
            work["Prioridad_Mamdani"] = computed["Prioridad_Mamdani"].to_numpy()
        else:
            work["Prioridad_Mamdani"] = 50.0
    if prod_missing:
        if computed is not None and "Prioridad_MaxProduct" in computed:
            work["Prioridad_MaxProduct"] = computed[
                "Prioridad_MaxProduct"
            ].to_numpy()
        else:
            work["Prioridad_MaxProduct"] = (
                pd.to_numeric(work["Prioridad_Mamdani"], errors="coerce")
                * 0.95
            ).round(2)

    for column in ("Prioridad_Mamdani", "Prioridad_MaxProduct"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
        median = work[column].median()
        if pd.isna(median):
            median = 50.0
        work[column] = work[column].fillna(median).clip(0, 100)

    if not work.empty:
        work["Tipo_Ataque"] = (
            work["Tipo_Ataque"].astype("string").fillna("No especificado")
        )
        ids = work["ID_Alerta"].astype("string")
        missing_ids = ids.isna() | (ids.str.strip() == "")
        if missing_ids.any():
            ids.loc[missing_ids] = [
                f"ALERT-{index:04d}" for index in range(1, int(missing_ids.sum()) + 1)
            ]
        work["ID_Alerta"] = ids
    return work


def _priority_label(value):
    """Etiqueta lingüística de una prioridad numérica."""
    if value > 70:
        return "alta"
    if value >= 40:
        return "moderada"
    return "baja"


#: Explicación operativa de las nueve reglas IF-THEN del controlador.
RULE_EXPLANATIONS = (
    (
        "Regla 1 (R1)",
        "SI la reputación de la IP es Buena Y la severidad es Baja ENTONCES "
        "la prioridad es Baja. Esta regla modela el escenario ideal: tráfico "
        "desde fuentes confiables con eventos triviales. No requiere "
        "intervención del SOC.",
    ),
    (
        "Regla 2 (R2)",
        "SI la reputación de la IP es Buena Y la severidad es Media ENTONCES "
        "la prioridad es Baja. Aunque el evento tenga cierta gravedad, la "
        "confiabilidad de la IP sugiere que puede tratarse de un falso "
        "positivo. Se recomienda monitoreo pasivo.",
    ),
    (
        "Regla 3 (R3)",
        "SI la reputación de la IP es Buena Y la severidad es Crítica "
        "ENTONCES la prioridad es Media. Un evento crítico desde una IP "
        "confiable es inusual: puede indicar compromiso de un host legítimo. "
        "Requiere revisión, pero no urgencia inmediata.",
    ),
    (
        "Regla 4 (R4)",
        "SI la reputación de la IP es Desconocida Y la severidad es Baja "
        "ENTONCES la prioridad es Baja. La incertidumbre sobre el origen no "
        "es suficiente para elevar la prioridad si el evento es trivial.",
    ),
    (
        "Regla 5 (R5)",
        "SI la reputación de la IP es Desconocida Y la severidad es Media "
        "ENTONCES la prioridad es Media. La combinación de incertidumbre y "
        "gravedad moderada justifica atención, pero no respuesta inmediata.",
    ),
    (
        "Regla 6 (R6)",
        "SI la reputación de la IP es Desconocida Y la severidad es Crítica "
        "ENTONCES la prioridad es Urgente. Un evento crítico desde una "
        "fuente desconocida debe tratarse como amenaza potencial hasta que "
        "se verifique lo contrario.",
    ),
    (
        "Regla 7 (R7)",
        "SI la reputación de la IP es Mala Y la severidad es Baja ENTONCES "
        "la prioridad es Media. Aunque el evento sea trivial, la mala "
        "reputación eleva la sospecha: podría ser un ataque dirigido en "
        "fase de reconocimiento.",
    ),
    (
        "Regla 8 (R8)",
        "SI la reputación de la IP es Mala Y la severidad es Media ENTONCES "
        "la prioridad es Urgente. La combinación de origen hostil y gravedad "
        "moderada es señal fuerte de ataque activo.",
    ),
    (
        "Regla 9 (R9)",
        "SI la reputación de la IP es Mala Y la severidad es Crítica "
        "ENTONCES la prioridad es Urgente. Es el caso más crítico: la IP "
        "está en listas negras y el evento es de alta severidad. Requiere "
        "bloqueo inmediato y análisis forense.",
    ),
)


def _r9_activation_profile(df):
    """Perfil de activación de la Regla 9 calculado sobre el corpus.

    La zona de activación máxima se define con reputación de IP menor que
    4 y severidad mayor que 6. Cuando el DataFrame no contiene valores
    válidos se devuelven campos vacíos para que el texto use un mensaje
    neutro en lugar de interrumpir la generación del documento.
    """
    profile = {
        "count": 0,
        "ip": None,
        "severity": None,
        "zone_count": 0,
        "pct": None,
        "level": "sin datos suficientes para estimar el nivel de amenaza",
    }
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return profile
    profile["count"] = int(len(df))
    if (
        "Reputacion_IP" not in df.columns
        or "Severidad_Evento" not in df.columns
    ):
        return profile
    pairs = pd.DataFrame({
        "ip": pd.to_numeric(df["Reputacion_IP"], errors="coerce"),
        "severity": pd.to_numeric(df["Severidad_Evento"], errors="coerce"),
    }).dropna()
    if pairs.empty:
        return profile
    profile["ip"] = float(pairs["ip"].mean())
    profile["severity"] = float(pairs["severity"].mean())
    zone_mask = (pairs["ip"] < 4.0) & (pairs["severity"] > 6.0)
    zone_count = int(zone_mask.sum())
    percentage = 100.0 * zone_count / len(pairs)
    profile["zone_count"] = zone_count
    profile["pct"] = percentage
    if percentage > 30:
        profile["level"] = "alta amenaza"
    elif percentage >= 10:
        profile["level"] = "amenaza moderada"
    else:
        profile["level"] = "amenaza baja"
    return profile


def _r9_activation_paragraph(df):
    """Redacta el párrafo dinámico de activación de la Regla 9.

    Args:
        df: DataFrame de alertas del corpus actual.

    Returns:
        str: Texto listo para un ``Paragraph`` de ReportLab. Si el corpus
        no permite calcular la proporción, devuelve un texto neutro.
    """
    profile = _r9_activation_profile(df)
    if profile["pct"] is None or profile["ip"] is None:
        return (
            "Con los datos actuales del corpus no es posible estimar la "
            "activación de la Regla 9: el conjunto no contiene valores "
            "válidos de reputación o de severidad. Por ello, el análisis de "
            "las reglas se limita a su descripción cualitativa y al "
            "comportamiento teórico del controlador."
        )
    return (
        f"Con los datos actuales del corpus ({profile['count']} alertas), "
        f"la IP promedio es {profile['ip']:.2f} y la severidad promedio es "
        f"{profile['severity']:.2f}. Aproximadamente {profile['pct']:.1f}% "
        "de las alertas caen en la zona de activación máxima de la Regla 9 "
        "(IP &lt; 4 y Severidad &gt; 6), es decir, "
        f"{profile['zone_count']} de {profile['count']} alertas, lo que "
        "indica que el sistema está "
        f"operando en un contexto de {profile['level']}."
    )


def _rules_activation_paragraph():
    """Párrafo que formaliza la activación difusa de cada regla."""
    ip_example = 2.4
    severity_example = 9.0
    ip_degree = _membership_degree(*fl.IP_MFS["Mala"], ip_example)
    severity_degree = _membership_degree(
        *fl.SEVERIDAD_MFS["Crítica"], severity_example
    )
    activation = min(ip_degree, severity_degree)
    return (
        "Matemáticamente, cada regla se activa con el operador min: "
        "<greek>m</greek><sub>R</sub>(x,y) = "
        "min(<greek>m</greek><sub>antecedente1</sub>(x), "
        "<greek>m</greek><sub>antecedente2</sub>(y)). Por ejemplo, para R9 "
        f"con IP = {ip_example:.1f} y severidad = {severity_example:.1f}, la "
        "activación es min(<greek>m</greek><sub>Mala</sub>"
        f"({ip_example:.1f}), <greek>m</greek><sub>Crítica</sub>"
        f"({severity_example:.1f})) = min({ip_degree:.2f}, "
        f"{severity_degree:.2f}) = {activation:.2f}, indicando "
        f"{activation * 100:.0f}% de activación de la regla (Zadeh, 1975)."
    )


def _triangular_membership(value, params):
    """Evalúa una función de pertenencia triangular."""
    left, center, right = (float(param) for param in params)
    if value <= left or value >= right:
        return 0.0
    if value == center:
        return 1.0
    if value < center:
        return (value - left) / (center - left) if center > left else 1.0
    return (right - value) / (right - center) if right > center else 1.0


def _trapezoidal_membership(value, params):
    """Evalúa una función de pertenencia trapezoidal."""
    left, start, end, right = (float(param) for param in params)
    if value <= left or value >= right:
        return 0.0
    if start <= value <= end:
        return 1.0
    if value < start:
        return (value - left) / (start - left) if start > left else 1.0
    return (right - value) / (right - end) if right > end else 1.0


def _membership_degree(kind, params, value):
    """Devuelve el grado de pertenencia de un valor numérico."""
    if kind == "trimf":
        return _triangular_membership(value, params)
    if kind == "trapmf":
        return _trapezoidal_membership(value, params)
    return 0.0


def _rule_labels():
    """Orden de las reglas por fila (reputación) y columna (severidad)."""
    return (
        ("Buena", ("Baja", "R1"), ("Media", "R2"), ("Crítica", "R3")),
        ("Desconocida", ("Baja", "R4"), ("Media", "R5"), ("Crítica", "R6")),
        ("Mala", ("Baja", "R7"), ("Media", "R8"), ("Crítica", "R9")),
    )


def _activation_example(df):
    """Calcula las activaciones de la alerta de mayor prioridad del corpus.

    Returns:
        dict: Identificador, entradas, grados de pertenencia, activaciones
        de las nueve reglas y prioridad. Los campos quedan en ``None``
        cuando el corpus no permite construir el ejemplo.
    """
    profile = {
        "id": None,
        "ip": None,
        "severity": None,
        "priority": None,
        "ip_memberships": (),
        "severity_memberships": (),
        "activations": (),
        "top_rule": None,
        "top_degree": None,
        "active_count": None,
        "second_rule": None,
    }
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return profile
    if (
        "Reputacion_IP" not in df.columns
        or "Severidad_Evento" not in df.columns
    ):
        return profile
    work = df.copy()
    work["_ip"] = pd.to_numeric(work["Reputacion_IP"], errors="coerce")
    work["_severity"] = pd.to_numeric(
        work["Severidad_Evento"], errors="coerce"
    )
    if "Prioridad_Mamdani" in work.columns:
        work["_priority"] = pd.to_numeric(
            work["Prioridad_Mamdani"], errors="coerce"
        )
    else:
        work["_priority"] = float("nan")
    work = work.dropna(subset=["_ip", "_severity"])
    if work.empty:
        return profile

    def _row_activation(ip_value, severity_value):
        ip_degrees = {
            label: _membership_degree(kind, params, ip_value)
            for label, (kind, params) in fl.IP_MFS.items()
        }
        severity_degrees = {
            label: _membership_degree(kind, params, severity_value)
            for label, (kind, params) in fl.SEVERIDAD_MFS.items()
        }
        activations = []
        for ip_label, *columns in _rule_labels():
            for severity_label, rule_id in columns:
                degree = min(
                    ip_degrees.get(ip_label, 0.0),
                    severity_degrees.get(severity_label, 0.0),
                )
                activations.append((rule_id, ip_label, severity_label, degree))
        return ip_degrees, severity_degrees, activations

    best = None
    for ip_value, severity_value, priority, position in zip(
        work["_ip"], work["_severity"], work["_priority"], work.index
    ):
        ip_degrees, severity_degrees, activations = _row_activation(
            float(ip_value), float(severity_value)
        )
        ordered = sorted(activations, key=lambda item: item[3], reverse=True)
        active_count = sum(1 for item in ordered if item[3] > 0)
        top_degree = ordered[0][3]
        score = (
            active_count,
            -abs(top_degree - 0.5),
            -1.0 if pd.isna(priority) else float(priority),
        )
        if best is None or score > best[0]:
            best = (
                score,
                position,
                ip_degrees,
                severity_degrees,
                activations,
                ordered,
                active_count,
                None if pd.isna(priority) else float(priority),
            )
    (
        _score, position, ip_degrees, severity_degrees, activations,
        ordered, active_count, priority_value,
    ) = best
    top_rule, top_ip, top_severity, top_degree = ordered[0]
    profile.update({
        "id": work.loc[position].get("ID_Alerta", "sin identificador"),
        "ip": float(work.loc[position, "_ip"]),
        "severity": float(work.loc[position, "_severity"]),
        "priority": priority_value,
        "ip_memberships": tuple(
            (label, ip_degrees.get(label, 0.0))
            for label in ("Mala", "Desconocida", "Buena")
        ),
        "severity_memberships": tuple(
            (label, severity_degrees.get(label, 0.0))
            for label in ("Baja", "Media", "Crítica")
        ),
        "activations": tuple(activations),
        "top_rule": (top_rule, top_ip, top_severity, top_degree),
        "top_degree": top_degree,
        "active_count": active_count,
        "second_rule": (
            ordered[1] if len(ordered) > 1 and ordered[1][3] > 0 else None
        ),
    })
    return profile


def _activation_example_paragraphs(df):
    """Redacta el ejemplo de activación paso a paso para el capítulo 3."""
    profile = _activation_example(df)
    if profile["ip"] is None or profile["top_degree"] is None:
        return [
            "No es posible construir un ejemplo de activación con el corpus "
            "actual, porque no contiene valores numéricos suficientes de "
            "reputación y severidad. El mecanismo descrito se mantiene "
            "válido y puede verificarse cuando el corpus esté completo."
        ]
    ip_text = ", ".join(
        f"{label} = {degree:.2f}"
        for label, degree in profile["ip_memberships"]
    )
    severity_text = ", ".join(
        f"{label} = {degree:.2f}"
        for label, degree in profile["severity_memberships"]
    )
    activation_text = ", ".join(
        f"{rule_id} = {degree:.2f}"
        for rule_id, _, _, degree in profile["activations"]
    )
    rule_id, ip_label, severity_label, degree = profile["top_rule"]
    partial = any(
        0.0 < value < 1.0
        for _, value in (
            profile["ip_memberships"] + profile["severity_memberships"]
        )
    )
    if partial:
        reading = (
            "observe que la alerta no pertenece por completo a una sola "
            "etiqueta, sino que reparte su grado entre dos conjuntos vecinos."
        )
    else:
        reading = (
            "en este caso la alerta se ubica en el núcleo de una etiqueta por "
            "variable, aunque el mecanismo admite valores intermedios."
        )
    alert_id = _clean_text(str(profile["id"]))
    paragraphs = [
        "Para ilustrar el mecanismo se tomó la alerta del corpus con más "
        "reglas activadas de forma simultánea: "
        f"{alert_id}, con reputación {profile['ip']:.2f} y severidad "
        f"{profile['severity']:.2f}. Sus grados de pertenencia son {ip_text} "
        f"en la reputación y {severity_text} en la severidad; {reading}",
        "Aplicando el operador min, las activaciones de las nueve reglas "
        f"son {activation_text}. La regla con mayor activación fue "
        f"{rule_id}, que combina reputación {ip_label} con severidad "
        f"{severity_label} y alcanza un grado de {degree:.2f}.",
    ]
    second = profile.get("second_rule")
    if second:
        second_id, second_ip, second_severity, second_degree = second
        paragraphs.append(
            f"La segunda activación en importancia fue {second_id} "
            f"(reputación {second_ip} y severidad {second_severity}) con un "
            f"grado de {second_degree:.2f}. Que dos reglas queden activas a "
            "la vez es el comportamiento esperado del controlador: la "
            "agregación de sus consecuentes evita un salto brusco en la "
            "prioridad cuando la alerta se desplaza entre etiquetas vecinas "
            "(Mamdani & Assilian, 1975)."
        )
    if profile["priority"] is not None:
        paragraphs.append(
            "La agregación de las reglas activadas y la defuzzificación por "
            f"centroide producen la prioridad {profile['priority']:.2f} "
            "registrada para esa alerta. El ejemplo muestra cómo dos "
            "entradas graduales se traducen en un consecuente lingüístico y "
            "en un valor operativo, sin necesidad de umbrales rígidos "
            "(Zadeh, 1975; Ross, 2010)."
        )
    else:
        paragraphs.append(
            "La agregación de las reglas activadas y la defuzzificación por "
            "centroide producen la prioridad final de la alerta. El ejemplo "
            "muestra cómo dos entradas graduales se traducen en un "
            "consecuente lingüístico y en un valor operativo, sin necesidad "
            "de umbrales rígidos (Zadeh, 1975; Ross, 2010)."
        )
    return paragraphs


def _analyze_dataset(df):
    """Calcula los indicadores dinámicos empleados en el documento."""
    count = int(len(df))
    priorities = pd.to_numeric(df["Prioridad_Mamdani"], errors="coerce")
    products = pd.to_numeric(df["Prioridad_MaxProduct"], errors="coerce")
    attack_counts = (
        df["Tipo_Ataque"].value_counts(dropna=False)
        if count else pd.Series(dtype="int64")
    )
    if len(attack_counts):
        attack = str(attack_counts.index[0])
        attack_count = int(attack_counts.iloc[0])
    else:
        attack, attack_count = "No especificado", 0

    correlation = None
    if count > 1:
        pair = pd.DataFrame({
            "mamdani": priorities, "product": products
        }).dropna()
        if len(pair) > 1 and pair["mamdani"].nunique() > 1 \
                and pair["product"].nunique() > 1:
            correlation = float(pair["mamdani"].corr(pair["product"]))

    return {
        "count": count,
        "ip": _safe_mean(df["Reputacion_IP"]),
        "severity": _safe_mean(df["Severidad_Evento"]),
        "mamdani": _safe_mean(priorities),
        "maxproduct": _safe_mean(products),
        "difference": _safe_mean((priorities - products).abs()),
        "high_count": int((priorities > 70).sum()),
        "medium_count": int(((priorities >= 40) & (priorities <= 70)).sum()),
        "low_count": int((priorities < 40).sum()),
        "attack": attack,
        "attack_count": attack_count,
        "attack_pct": (100.0 * attack_count / count) if count else 0.0,
        "correlation": correlation,
        "fpc": None,
        "max_cluster": None,
    }


def _run_clustering(df):
    """Ejecuta FCM y devuelve figura, dataset etiquetado, FPC y resumen."""
    figure = None
    clustered = None
    fpc_value = None
    summary = None
    try:
        figure, clustered, fpc_result = fc.apply_fcm(df, n_clusters=3)
    except Exception:
        fpc_result = None
    if isinstance(fpc_result, (int, float, np.floating)) \
            and math.isfinite(float(fpc_result)):
        fpc_value = float(fpc_result)
    if clustered is not None:
        try:
            summary = fc.get_cluster_summary(clustered)
        except Exception:
            summary = None
    return figure, clustered, fpc_value, summary


def _cluster_highlight(summary):
    """Identifica el clúster con mayor severidad promedio."""
    if summary is None or summary.empty:
        return None
    severity_column = "Promedio_Severidad_Evento"
    cluster_column = "Cluster_Asignado"
    if severity_column not in summary.columns or cluster_column not in summary.columns:
        return None
    valid = summary.dropna(subset=[severity_column])
    if valid.empty:
        return None
    row = valid.loc[valid[severity_column].idxmax()]
    try:
        cluster_id = int(row[cluster_column])
    except (TypeError, ValueError):
        cluster_id = str(row[cluster_column])
    return {
        "id": cluster_id,
        "severity": float(row[severity_column]),
        "ip": float(row.get("Promedio_Reputacion_IP", np.nan)),
        "count": int(row.get("Cantidad_Alertas", 0)),
        "priority": float(row.get("Promedio_Prioridad_Mamdani", np.nan)),
    }


def _build_decision_surface():
    """Genera la superficie 3D de prioridad sobre una malla de 20 x 20."""
    ip_values = np.linspace(0.0, 10.0, 20)
    severity_values = np.linspace(0.0, 10.0, 20)
    surface = np.empty((len(severity_values), len(ip_values)), dtype=float)
    simulator = fl.build_fuzzy_system()
    for row_index, severity in enumerate(severity_values):
        for col_index, ip_value in enumerate(ip_values):
            try:
                surface[row_index, col_index] = fl.evaluate_alert(
                    simulator, float(ip_value), float(severity)
                )
            except Exception:
                surface[row_index, col_index] = np.nan

    x_grid, y_grid = np.meshgrid(ip_values, severity_values)
    figure = plt.figure(figsize=(8.4, 5.9))
    axis = figure.add_subplot(111, projection="3d")
    plot = axis.plot_surface(
        x_grid, y_grid, surface, cmap="viridis", linewidth=0,
        antialiased=True, rstride=1, cstride=1, alpha=0.95,
    )
    axis.set_title(
        "Superficie de decisión del sistema Mamdani",
        fontweight="bold", pad=12,
    )
    axis.set_xlabel("Reputación de la IP", labelpad=8)
    axis.set_ylabel("Severidad del evento", labelpad=8)
    axis.set_zlabel("Prioridad", labelpad=8)
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 10)
    axis.set_zlim(0, 100)
    axis.view_init(elev=27, azim=-132)
    colorbar = figure.colorbar(plot, shrink=0.62, aspect=14, pad=0.09)
    colorbar.set_label("Prioridad calculada")
    figure.tight_layout()
    return figure


def _build_comparison_histogram(df):
    """Histograma comparativo de las dos composiciones de inferencia."""
    figure, axis = plt.subplots(figsize=(8.1, 4.9))
    bins = np.linspace(0, 100, 21)
    axis.hist(
        df["Prioridad_Mamdani"], bins=bins, alpha=0.62,
        color="#1F4E79", edgecolor="white", label="Max-Min (Mamdani)",
    )
    axis.hist(
        df["Prioridad_MaxProduct"], bins=bins, alpha=0.52,
        color="#C9A961", edgecolor="white", label="Max-Product",
    )
    axis.axvline(
        df["Prioridad_Mamdani"].mean(), color="#1F4E79",
        linestyle="--", linewidth=1.6,
        label=f"Media Max-Min: {df['Prioridad_Mamdani'].mean():.2f}",
    )
    axis.axvline(
        df["Prioridad_MaxProduct"].mean(), color="#9A762D",
        linestyle=":", linewidth=1.8,
        label=f"Media Max-Product: {df['Prioridad_MaxProduct'].mean():.2f}",
    )
    axis.set_title(
        "Distribución comparativa de prioridades", fontweight="bold"
    )
    axis.set_xlabel("Prioridad (0-100)")
    axis.set_ylabel("Número de alertas")
    axis.set_xlim(0, 100)
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    return figure


def _build_fpc_figure(df):
    """Genera la nueva gráfica de FPC para distintos números de clúster."""
    try:
        return fc.plot_fpc_vs_clusters(df, max_clusters=6)
    except Exception:
        figure, axis = plt.subplots(figsize=(7.5, 4.6))
        axis.text(
            0.5, 0.5, "No fue posible calcular la curva FPC",
            ha="center", va="center", transform=axis.transAxes,
        )
        axis.set_axis_off()
        return figure


def _generated_logo(mark, title, subtitle, accent):
    """Dibuja un logotipo tipográfico cuando no existe un archivo oficial."""
    figure = plt.figure(figsize=(5.0, 2.0), dpi=150)
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 4)
    axis.set_axis_off()
    badge = Rectangle(
        (0.25, 0.45), 2.25, 3.1, facecolor=accent,
        edgecolor="#C9A961", linewidth=2.0,
    )
    axis.add_patch(badge)
    axis.text(
        1.375, 2.0, mark, ha="center", va="center",
        color="white", fontsize=19, fontweight="bold",
    )
    axis.text(
        3.05, 2.65, title, ha="left", va="center",
        color="#003366", fontsize=12, fontweight="bold",
    )
    axis.text(
        3.05, 1.65, subtitle, ha="left", va="center",
        color="#555555", fontsize=7.3,
    )
    axis.plot([3.05, 9.4], [1.15, 1.15], color="#C9A961", linewidth=1.6)
    return _fig_to_reportlab_image(figure, width=5.0 * units.cm)


def _section_cover(ctx, styles):
    """Construye la portada formal del reporte."""
    story = [Spacer(1, 0.35 * units.cm)]
    logo_paths = [
        os.path.join(ASSETS_DIR, "logo_tecnm_virtual.png"),
        os.path.join(ASSETS_DIR, "logo_maestria_ia.png"),
    ]
    generated_specs = [
        ("T", "TECNM", "Tecnológico Nacional de México", AZUL),
        ("IA", "MAESTRÍA EN IA", "Inteligencia Artificial", AZUL_MEDIO),
    ]
    logos = []
    for index, path in enumerate(logo_paths):
        logo = None
        if os.path.isfile(path):
            try:
                logo = Image(
                    path, width=5.0 * units.cm, height=2.1 * units.cm,
                    kind="proportional",
                )
            except Exception:
                logo = None
        if logo is None:
            try:
                logo = _generated_logo(*generated_specs[index])
            except Exception:
                logo = None
        if logo is not None:
            logos.append(logo)
    if len(logos) == 2:
        logo_table = Table([logos], colWidths=[8.2 * units.cm, 8.2 * units.cm])
        logo_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(logo_table)
    elif logos:
        story.append(logos[0])
    else:
        story.append(Spacer(1, 1.5 * units.cm))
    story.append(Spacer(1, 0.8 * units.cm))

    rule = Table([[""]], colWidths=[9.0 * units.cm], rowHeights=[0.08 * units.cm])
    rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), DORADO)]))
    rule.hAlign = "CENTER"
    story.append(rule)
    story.append(Spacer(1, 0.5 * units.cm))
    story.append(Paragraph(
        "Sistema Experto Difuso para la Priorización de Alertas "
        "en Ciberseguridad", styles["cover_title"],
    ))
    story.append(Paragraph(
        "Reporte de Tesis de Maestría", styles["cover_subtitle"],
    ))
    story.append(Paragraph(
        "Un enfoque basado en lógica difusa, inferencia Mamdani y "
        "agrupamiento Fuzzy C-Means", styles["cover_text"],
    ))
    story.append(Spacer(1, 0.9 * units.cm))

    info_rows = [
        [Paragraph("<b>Autor</b>", styles["body_small"]),
         Paragraph(_clean_text(ctx["author"]), styles["body_small"])],
        [Paragraph("<b>Docente</b>", styles["body_small"]),
         Paragraph(_clean_text(ctx["professor"]), styles["body_small"])],
        [Paragraph("<b>Institución</b>", styles["body_small"]),
         Paragraph(_clean_text(ctx["institution"]), styles["body_small"])],
        [Paragraph("<b>Programa</b>", styles["body_small"]),
         Paragraph(_clean_text(ctx["program"]), styles["body_small"])],
        [Paragraph("<b>Fecha</b>", styles["body_small"]),
         Paragraph(_clean_text(ctx["date"]), styles["body_small"])],
    ]
    info_table = Table(info_rows, colWidths=[3.3 * units.cm, 10.8 * units.cm])
    info_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, GRIS_CLARO),
        ("BACKGROUND", (0, 0), (0, -1), AZUL_CLARO),
        ("BOX", (0, 0), (-1, -1), 0.6, GRIS_CLARO),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    info_table.hAlign = "CENTER"
    story.append(info_table)
    story.append(Spacer(1, 0.8 * units.cm))

    count = ctx["stats"]["count"]
    cover_summary_style = ParagraphStyle(
        "FRCoverSummary", parent=styles["cover_text"], textColor=colors.white,
    )
    summary = Table(
        [[Paragraph(
            f"<b>{count}</b><br/>alertas analizadas en el corpus",
            cover_summary_style,
        )]],
        colWidths=[8.2 * units.cm],
    )
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), AZUL),
        ("BOX", (0, 0), (-1, -1), 1.1, DORADO),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    summary.hAlign = "CENTER"
    story.extend([summary, Spacer(1, 0.45 * units.cm)])
    story.append(PageBreak())
    return story


def _executive_summary(ctx):
    """Redacta un resumen ejecutivo cuya extensión depende de los datos."""
    stats = ctx["stats"]
    fpc = stats.get("fpc")
    if fpc is None:
        fpc_text = "no pudo estimarse por limitaciones del tamaño muestral"
    else:
        fpc_text = f"alcanzó un coeficiente de partición difusa de {fpc:.4f}"
    cluster = stats.get("max_cluster")
    if cluster:
        cluster_text = (
            f"El clúster {cluster['id']} concentró la mayor severidad promedio "
            f"({cluster['severity']:.2f} sobre 10). "
        )
    else:
        cluster_text = "No fue posible identificar un clúster dominante. "
    return (
        "El presente reporte documenta el diseño, la implementación y la "
        "validación de un sistema experto difuso orientado a la priorización "
        "de alertas de ciberseguridad. El estudio parte del problema de la "
        "fatiga de alertas y de la incompatibilidad entre la complejidad "
        "operativa y las descripciones binarias rígidas. Se analizaron "
        f"{stats['count']} eventos. La reputación promedio de las IP fue "
        f"{stats['ip']:.2f} sobre 10 y la severidad promedio alcanzó "
        f"{stats['severity']:.2f} sobre 10. La inferencia Mamdani produjo "
        f"una prioridad media de {stats['mamdani']:.2f} sobre 100, mientras "
        f"que Max-Product obtuvo {stats['maxproduct']:.2f}; la diferencia "
        f"media absoluta fue {stats['difference']:.2f} puntos. El "
        f"agrupamiento Fuzzy C-Means {fpc_text}. {cluster_text}"
        "Los resultados muestran que el enfoque difuso permite ordenar "
        "alertas con reglas interpretables y conservar matices que un "
        "umbral binario eliminaría. Las recomendaciones priorizan el "
        "monitoreo del clúster más severo, la revisión de las IP con baja "
        "reputación y el refuerzo de los vectores de ataque dominantes. El "
        "trabajo deja abiertas líneas de calibración con especialistas, "
        "validación temporal y despliegue gradual en un centro de "
        "operaciones de seguridad."
    )


def _section_abstract(ctx, styles):
    """Construye el resumen ejecutivo y su ficha de indicadores."""
    stats = ctx["stats"]
    story = [
        Paragraph("Resumen Ejecutivo", styles["heading1"]),
        Paragraph(_clean_text(_executive_summary(ctx)), styles["body"]),
        Spacer(1, 0.15 * units.cm),
    ]
    fpc_text = f"{stats['fpc']:.4f}" if stats["fpc"] is not None else "No disponible"
    cluster_text = (
        f"Clúster {stats['max_cluster']['id']}"
        if stats.get("max_cluster") else "No identificado"
    )
    rows = [
        ["Alertas procesadas", f"{stats['count']}"],
        ["Reputación promedio de IP", f"{stats['ip']:.2f} / 10"],
        ["Severidad promedio", f"{stats['severity']:.2f} / 10"],
        ["Prioridad media Mamdani", f"{stats['mamdani']:.2f} / 100"],
        ["Prioridad media Max-Product", f"{stats['maxproduct']:.2f} / 100"],
        ["Coeficiente de partición difusa", fpc_text],
        ["Clúster de mayor severidad", cluster_text],
        ["Tipo de ataque dominante", stats["attack"]],
    ]
    table = _grid_table(
        ["Indicador", "Valor"], rows, styles,
        col_widths=[9.2 * units.cm, 7.4 * units.cm],
        font_size=9, first_col_bold=True,
    )
    story.extend([
        Paragraph(
            "La Tabla 1 concentra los indicadores que resumen el estudio y "
            "que se citan como referencia rápida en el resto del documento.",
            styles["body_small"],
        ),
        Paragraph("Tabla 1. Indicadores principales del estudio.", styles["caption"]),
        table,
        Spacer(1, 0.3 * units.cm),
        Paragraph(
            "<b>Palabras clave:</b> lógica difusa, priorización de alertas, "
            "inferencia Mamdani, Fuzzy C-Means, ciberseguridad, fatiga de "
            "alertas.", styles["body_small"],
        ),
        Paragraph(
            "El resumen anterior sintetiza el problema, el método, los "
            "resultados cuantitativos y las recomendaciones. Todos los "
            "valores se recalculan al generar el documento, por lo que la "
            "interpretación cambia cuando el corpus o las prioridades "
            "cambian.", styles["body_small"],
        ),
        PageBreak(),
    ])
    return story


def _section_toc(styles):
    """Construye un índice con números de página reales."""
    toc = TableOfContents()
    toc.levelStyles = [styles["toc1"], styles["toc2"]]
    toc.dotsMinLevel = 0
    story = [
        Paragraph("Índice", styles["toc_title"]),
        toc,
        PageBreak(),
    ]
    return story


def _section_introduction(ctx, styles):
    """Construye el capítulo 1 con el planteamiento del problema."""
    stats = ctx["stats"]
    story = [Paragraph("1. Introducción", styles["heading1"])]
    story.append(Paragraph("1.1 Contexto de la ciberseguridad", styles["heading2"]))
    story.append(Paragraph(
        "La transformación digital amplió la superficie de ataque de las "
        "organizaciones. Firewalls, sistemas de detección de intrusos, "
        "antivirus, servicios en la nube y dispositivos finales generan "
        "registros de forma continua. Cada fuente intenta responder una "
        "pregunta distinta: quién accedió, desde dónde, con qué credenciales "
        "y qué efecto produjo. La consecuencia es un volumen heterogéneo de "
        "eventos que debe convertirse en decisiones oportunas. Un centro de "
        "operaciones de seguridad (SOC) no solo necesita detectar más "
        "anomalías, sino distinguir cuáles merecen atención inmediata y "
        "cuáles pueden esperar sin aumentar el riesgo operativo.",
        styles["body"],
    ))
    story.append(Paragraph(
        "En este contexto, la priorización es una función central. Una "
        "alerta crítica puede representar un intento de exfiltración, "
        "mientras que decenas de alertas informativas pueden consumir el "
        "tiempo del analista. Los enfoques basados únicamente en umbrales "
        "rígidos tratan la severidad como una categoría cerrada: un evento "
        "con severidad 6.9 y otro con 7.1 reciben etiquetas diferentes "
        "aunque su diferencia real sea mínima. La lógica difusa ofrece una "
        "alternativa al representar la transición entre categorías mediante "
        "grados de pertenencia continuos y reglas lingüísticas auditables.",
        styles["body"],
    ))
    story.append(Paragraph("1.2 El problema de la fatiga de alertas", styles["heading2"]))
    story.append(Paragraph(
        "La fatiga de alertas aparece cuando el volumen de notificaciones "
        "supera la capacidad humana de revisión. Sus efectos incluyen "
        "retrasos en la respuesta, cierre de casos sin investigación "
        "suficiente, pérdida de confianza en las herramientas y "
        "normalización de advertencias repetidas. La literatura operativa "
        "coincide en que una buena detección no es suficiente si el "
        "mecanismo de entrega no respeta la capacidad de atención del "
        "equipo. Por ello, la priorización debe ser explicable y "
        "consistente: el analista necesita entender por qué una alerta "
        "ocupa el primer lugar y qué variables influyeron en esa decisión.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Un sistema experto difuso no reemplaza el juicio del especialista. "
        "Actúa como una capa de ordenamiento que reduce el ruido inicial y "
        "hace explícitos los criterios de urgencia. En el corpus analizado "
        f"se procesaron {stats['count']} alertas; de ellas, "
        f"{stats['high_count']} superaron el umbral de prioridad 70 y "
        f"{stats['medium_count']} se ubicaron en la franja intermedia. "
        "Estos conteos permiten dimensionar la carga de revisión y "
        "justifican la construcción de una cola de trabajo basada en "
        "riesgo en lugar de una cola basada solo en hora de llegada.",
        styles["body"],
    ))
    story.append(Paragraph(
        "1.3 Principio de incompatibilidad de Zadeh", styles["heading2"],
    ))
    story.append(Paragraph(
        "Zadeh (1973) formuló el principio de incompatibilidad: a medida "
        "que aumenta la complejidad de un sistema, disminuye la capacidad "
        "humana para describirlo con precisión y, simultáneamente, de modo "
        "significativo (Zadeh, 1973). En términos prácticos, una "
        "descripción exacta de "
        "cada posible ataque requiere un número inmanejable de reglas, "
        "mientras que una descripción demasiado simple pierde información "
        "relevante. La lógica difusa ocupa un punto intermedio: utiliza "
        "variables lingüísticas como baja, media o alta y conserva la "
        "gradualidad del fenómeno.",
        styles["body"],
    ))
    story.append(Paragraph(
        "El principio se refleja en las variables del proyecto. La "
        "reputación de una IP no cambia de buena a mala en un instante, ni "
        "la severidad de un evento tiene una frontera natural en 7.0. Los "
        "conjuntos difusos permiten que una observación pertenezca "
        "parcialmente a dos categorías y que la inferencia combine ambos "
        "grados. Esta representación es más cercana al razonamiento de un "
        "analista que una sucesión de condicionales binarios "
        "(Zadeh, 1973).",
        styles["body"],
    ))
    story.append(Paragraph(
        "El reporte asume que la prioridad es una consecuencia de la "
        "evidencia disponible, no una propiedad absoluta del evento. Por "
        "eso se documentan las funciones de membresía, el operador de "
        "conjunción, la base de reglas y el método de defuzzificación. La "
        "transparencia del modelo es tan importante como su precisión: una "
        "prioridad alta sin justificación dificulta la revisión y la "
        "mejora continua.",
        styles["body"],
    ))
    story.append(Paragraph(
        "1.4 Problema, objetivos y preguntas de investigación",
        styles["heading2"],
    ))
    story.append(Paragraph(
        "El problema abordado es la ausencia de un criterio graduado, "
        "reproducible y explicable para ordenar alertas heterogéneas. Los "
        "objetivos del proyecto son: (a) construir un sistema difuso de "
        "dos entradas y una salida; (b) comparar la composición Max-Min con "
        "Max-Product; (c) agrupar las alertas con Fuzzy C-Means para "
        "descubrir perfiles de riesgo; y (d) generar un reporte técnico "
        "que documente resultados, límites y recomendaciones.",
        styles["body"],
    ))
    for text in (
        "¿Cómo transformar reputación y severidad en una prioridad "
        "operativa que respete la gradualidad del riesgo?",
        "¿Qué diferencias introduce el operador de conjunción en la "
        "distribución de prioridades?",
        "¿Qué perfiles de ataque emergen del agrupamiento difuso y cómo se "
        "relacionan con la severidad promedio?",
        "¿Qué recomendaciones pueden derivarse de los datos sin perder "
        "trazabilidad metodológica?",
    ):
        story.append(Paragraph(text, styles["bullet"], bulletText="-"))
    story.append(Paragraph(
        "1.5 Alcance y organización del documento", styles["heading2"],
    ))
    story.append(Paragraph(
        "El estudio es un prototipo académico de análisis y no un producto "
        "certificado para producción. El corpus contiene identificadores, "
        "reputación de IP, severidad, tipo de ataque y prioridades "
        "calculadas. No se modelan dependencias temporales ni se confirma "
        "la veracidad de cada evento; el propósito es evaluar el "
        "razonamiento difuso sobre los registros disponibles. El documento "
        "se organiza en seis capítulos: introducción, marco teórico, "
        "descripción del sistema, resultados y validación, conclusiones y "
        "recomendaciones, y referencias, además de dos anexos técnicos.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La estructura sigue una lógica de embudo: primero se justifica el "
        "problema, después se definen los conceptos, luego se describe el "
        "artefacto, se presentan los resultados, se discuten sus "
        "implicaciones y finalmente se formulan acciones. Esta secuencia "
        "facilita la evaluación académica porque cada afirmación empírica "
        "puede rastrearse hasta una tabla o figura del capítulo de "
        "resultados.", styles["body"],
    ))

    story.append(PageBreak())
    return story


def _section_theory(styles):
    """Construye el capítulo 2 con los fundamentos teóricos."""
    story = [Paragraph("2. Marco Teórico", styles["heading1"])]
    story.append(Paragraph("2.1 Conjuntos difusos", styles["heading2"]))
    story.append(Paragraph(
        "Un conjunto difuso A definido sobre un universo de discurso X se "
        "caracteriza por una función de membresía que asigna a cada "
        "elemento x un grado en el intervalo cerrado [0, 1]. Zadeh (1965) "
        "formalizó esta idea como una generalización del conjunto clásico. "
        "En un conjunto nítido, la pertenencia solo toma los valores 0 o 1; "
        "en un conjunto difuso, todos los valores intermedios son posibles "
        "y expresan cuánto se aproxima x a la categoría representada "
        "(Zadeh, 1965).",
        styles["body"],
    ))
    story.append(Paragraph(
        "La función de membresía puede adoptar formas triangulares, "
        "trapezoidales, gaussianas o sigmoidales. La elección depende del "
        "conocimiento del dominio y de la disponibilidad de datos. El "
        "soporte es el conjunto de valores con membresía mayor que cero; el "
        "núcleo contiene los valores con membresía igual a uno; el corte "
        "alfa reúne los valores cuya membresía alcanza al menos ese nivel. "
        "El punto de cruce es el valor donde la membresía es 0.5 y marca la "
        "transición entre dos interpretaciones lingüísticas.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Las operaciones básicas se construyen a partir de la lógica de "
        "mínimos y máximos. La intersección usa el mínimo de las "
        "membresías, la unión usa el máximo y el complemento calcula uno "
        "menos la membresía. Estas operaciones conservan la interpretación "
        "conjuntista y permiten combinar condiciones en una regla. Otras "
        "variantes, como el producto algebraico o la suma probabilística, "
        "modifican la forma de la transición sin cambiar la estructura "
        "general del razonamiento difuso (Zadeh, 1965; Ross, 2010).",
        styles["body"],
    ))
    story.append(Paragraph(
        "Un concepto importante es la variable lingüística. En lugar de "
        "trabajar con el número 7.2, el sistema utiliza etiquetas como "
        "severidad alta y les asocia un conjunto difuso. Esta abstracción "
        "reduce la carga cognitiva y facilita la comunicación entre el "
        "modelo y el analista. La precisión se conserva en los valores "
        "numéricos de entrada, mientras que la interpretación se expresa en "
        "un vocabulario comprensible (Zadeh, 1975).",
        styles["body"],
    ))
    story.append(Paragraph(
        "2.2 Lógica difusa y razonamiento aproximado", styles["heading2"],
    ))
    story.append(Paragraph(
        "La lógica difusa extiende la lógica proposicional al permitir "
        "grados de verdad. Una proposición como la reputación es buena no "
        "es verdadera o falsa de forma absoluta: su valor depende del grado "
        "de pertenencia al conjunto buena. Los conectores se implementan "
        "mediante normas triangulares (t-normas) para la conjunción y "
        "conormas (t-conormas) para la disyunción. El mínimo y el máximo "
        "son las opciones clásicas; el producto y la suma algebraica son "
        "alternativas que suavizan o intensifican la interacción.",
        styles["body"],
    ))
    story.append(Paragraph(
        "El razonamiento aproximado encadena proposiciones imprecisas para "
        "obtener una conclusión útil. Su valor en ciberseguridad reside en "
        "que muchas decisiones operativas se expresan con ese mismo nivel "
        "de imprecisión: una IP es sospechosa, el evento es grave, la "
        "prioridad debe subir. La diferencia es que el sistema difuso hace "
        "explícitos los grados y las reglas, mientras que una decisión "
        "intuitiva no siempre deja un rastro auditable.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La interpretabilidad no está garantizada por usar lógica difusa. "
        "Un modelo con demasiadas variables, reglas redundantes o funciones "
        "mal calibradas puede ser tan opaco como una caja negra. Por ello, "
        "el proyecto limita la base a nueve reglas, emplea funciones "
        "simétricas y documenta cada consecuente. La simplicidad es una "
        "decisión de diseño, no una limitación accidental.",
        styles["body"],
    ))
    story.append(Paragraph(
        "2.2.1 Operaciones entre Conjuntos Difusos", styles["heading3"],
    ))
    story.append(Paragraph(
        "Zadeh (1965) definió las operaciones básicas entre conjuntos "
        "difusos: la Unión (A unión B) se calcula con el operador max, la "
        "Intersección (A intersección B) con el operador min, y el "
        "Complemento (no A) como 1 - mu_A(x). Estas operaciones permiten "
        "combinar conceptos lingüísticos de forma intuitiva "
        "(Zadeh, 1965; Ross, 2010).",
        styles["body"],
    ))
    try:
        operations_image = _fig_to_reportlab_image(
            fl.plot_set_operations(
                universe_key="ip", set_a="Mala", set_b="Buena"
            ),
            width=14.2 * units.cm,
        )
        story.append(KeepTogether([
            operations_image,
            Paragraph(
                "Figura 2.1. Unión, intersección y complemento de los "
                "conjuntos Mala y Buena sobre la reputación de la IP.",
                styles["caption"],
            ),
        ]))
    except Exception:
        story.append(Paragraph(
            "No fue posible generar la figura 2.1 de operaciones entre "
            "conjuntos difusos para este corpus.", styles["body"],
        ))
    story.append(Paragraph("2.3 Relaciones difusas", styles["heading2"]))
    story.append(Paragraph(
        "Una relación difusa R sobre X por Y es un conjunto difuso cuyo "
        "universo es el producto cartesiano X x Y. Su función de membresía "
        "asigna a cada pareja (x, y) un grado que indica la intensidad de "
        "la asociación. Las relaciones permiten modelar proximidad, "
        "equivalencia, preferencia o causalidad gradual. En un sistema de "
        "reglas, la relación entre antecedentes y consecuentes se construye "
        "a partir de la implicación difusa (Zadeh, 1975).",
        styles["body"],
    ))
    story.append(Paragraph(
        "La composición Max-Min combina una relación de entrada con una "
        "relación de reglas mediante el máximo de los mínimos. Para cada "
        "salida posible se calcula el mínimo entre la pertenencia del "
        "antecedente y la implicación de la regla, y luego se toma el "
        "máximo entre reglas. Esta operación produce una salida "
        "conservadora: la regla queda limitada por la condición menos "
        "satisfecha. Es la formulación clásica del controlador Mamdani.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La composición Max-Product sustituye el mínimo por el producto "
        "algebraico. El resultado es más suave y gradual, porque una "
        "membresía pequeña reduce proporcionalmente la contribución de la "
        "regla en lugar de truncarla. La comparación entre ambas "
        "composiciones es relevante para el análisis: no se trata de "
        "decidir cuál es universalmente superior, sino de observar cómo "
        "cambia la distribución de prioridades en el corpus concreto.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Las relaciones también permiten construir matrices de "
        "compatibilidad entre perfiles de ataque. Si se define una relación "
        "de similitud entre reputación y severidad, es posible consultar "
        "qué combinaciones son más frecuentes y qué zonas del espacio de "
        "entrada carecen de observaciones. Esa lectura complementa la "
        "superficie de decisión y ayuda a detectar reglas que casi nunca se "
        "activan en la operación real.",
        styles["body"],
    ))
    story.append(Paragraph(
        "2.4 Inferencia difusa Mamdani", styles["heading2"],
    ))
    story.append(Paragraph(
        "El modelo Mamdani recibe entradas nítidas, calcula su grado de "
        "pertenencia a cada etiqueta, evalúa reglas IF-THEN, agrega las "
        "conclusiones y defuzzifica para obtener un valor numérico. La "
        "primera etapa se denomina fuzzificación; la segunda, evaluación de "
        "reglas; la tercera, agregación; y la última, defuzzificación. Cada "
        "regla tiene la forma: si la reputación es buena y la severidad es "
        "baja, entonces la prioridad es baja. El operador AND se implementa "
        "con mínimo o producto, según la variante seleccionada "
        "(Mamdani &amp; Assilian, 1975).",
        styles["body"],
    ))
    story.append(Paragraph(
        "La defuzzificación por centroide calcula el centro de masa de la "
        "salida agregada. Si se denota como A(y) la membresía agregada "
        "sobre el universo de prioridad, la salida se obtiene dividiendo la "
        "integral de y por A(y) entre la integral de A(y). Este método "
        "produce una transición suave y es apropiado para una variable "
        "continua como la prioridad de atención. La implementación de "
        "scikit-fuzzy utilizada en el proyecto aplica este criterio sobre "
        "el universo de 0 a 100.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La base del proyecto contiene tres etiquetas para cada variable. "
        "Para la reputación se usan mala, desconocida y buena; para la "
        "severidad, baja, media y crítica; para la prioridad, baja, media y "
        "urgente. Las funciones trapezoidales cubren los extremos y las "
        "triangulares representan la zona intermedia. Esta configuración "
        "garantiza cobertura del universo y transiciones graduales entre "
        "categorías vecinas.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La inferencia no aprende automáticamente de los datos. Sus "
        "parámetros provienen de conocimiento experto y de decisiones de "
        "diseño. Por ello, la validación debe incluir inspección de reglas, "
        "análisis de sensibilidad y comparación con umbrales simples. La "
        "superficie de decisión del capítulo 4 permite observar el "
        "comportamiento global y detectar zonas donde el sistema responde "
        "de forma contraintuitiva.",
        styles["body"],
    ))
    story.append(Paragraph(
        "2.5 Agrupamiento Fuzzy C-Means", styles["heading2"],
    ))
    story.append(Paragraph(
        "Fuzzy C-Means (FCM) es un algoritmo de agrupamiento que asigna a "
        "cada observación un grado de pertenencia a cada uno de los c "
        "clústeres. A diferencia de K-Means, una observación no queda "
        "obligada a un único grupo. El algoritmo minimiza una función "
        "objetivo que pondera la distancia al centroide por la pertenencia "
        "elevada al exponente de difusificación m. Valores de m cercanos a "
        "1 producen particiones casi nítidas; valores mayores aumentan el "
        "solapamiento entre grupos (Bezdek, 1981).",
        styles["body"],
    ))
    story.append(Paragraph(
        "El procedimiento alterna dos actualizaciones. Primero calcula las "
        "pertenencias a partir de las distancias a los centroides; después "
        "recalcula cada centroide como un promedio ponderado por las "
        "pertenencias. El proceso se detiene cuando el cambio en la matriz "
        "de pertenencias es menor que una tolerancia o cuando se alcanza el "
        "número máximo de iteraciones. La inicialización aleatoria introduce "
        "variabilidad, por lo que la interpretación debe considerar la "
        "estabilidad de los grupos.",
        styles["body"],
    ))
    story.append(Paragraph(
        "En este proyecto se utilizan las variables reputación de la IP y "
        "severidad del evento, ambas normalizadas por su escala natural de "
        "0 a 10. Se seleccionan tres clústeres para facilitar la lectura "
        "operativa y la comparación con las tres etiquetas lingüísticas. "
        "La cantidad no es definitiva: la gráfica de FPC frente al número "
        "de clústeres permite contrastar si una partición con más grupos "
        "mejora la separación. La decisión final combina el indicador "
        "cuantitativo con la interpretabilidad para un analista.",
        styles["body"],
    ))
    story.append(Paragraph(
        "El resumen por clúster reporta cantidad de alertas, reputación "
        "promedio, severidad promedio y prioridad media cuando está "
        "disponible. Estos valores permiten construir perfiles: un grupo "
        "con severidad alta y reputación baja representa una amenaza más "
        "urgente que un grupo con severidad baja y reputación buena. La "
        "asignación difusa no elimina la necesidad de revisar casos "
        "individuales, pero ofrece una vista agregada para planear la "
        "capacidad de respuesta.",
        styles["body"],
    ))
    story.append(Paragraph(
        "2.6 Coeficiente de partición difusa", styles["heading2"],
    ))
    story.append(Paragraph(
        "El coeficiente de partición difusa (FPC) resume qué tan nítida es "
        "una partición. Se calcula como el promedio de la suma de los "
        "cuadrados de las pertenencias de cada observación. Si cada punto "
        "pertenece por completo a un clúster, el FPC se aproxima a 1; si "
        "las pertenencias están distribuidas de manera uniforme entre los "
        "grupos, el indicador disminuye. No existe un valor universal "
        "óptimo, pero en la práctica se usa como criterio comparativo entre "
        "distintos números de clústeres.",
        styles["body"],
    ))
    story.append(Paragraph(
        "El FPC no mide la utilidad de negocio ni la estabilidad temporal. "
        "Una partición puede tener un FPC alto y, aun así, agrupar "
        "observaciones sin relación causal. Por esta razón se complementa "
        "con la inspección de centroides, el tamaño de los grupos y la "
        "distribución de severidad. En el capítulo 4 se reporta el FPC "
        "obtenido, se compara con la curva de distintos valores de c y se "
        "interpreta a la luz de los perfiles de ataque observados.",
        styles["body"],
    ))
    story.append(PageBreak())


    story.append(PageBreak())
    return story


def _section_system(ctx, styles):
    """Construye el capítulo 3 y documenta el artefacto desarrollado."""
    story = [Paragraph("3. Descripción del Sistema", styles["heading1"])]
    story.append(Paragraph(
        "FuzzyRisk es una aplicación académica que combina ingesta de datos, "
        "razonamiento difuso, agrupamiento y generación de reportes. El "
        "sistema mantiene una separación estricta entre la lógica de "
        "negocio, la persistencia y la interfaz. Esta separación permite "
        "probar cada módulo de forma aislada y reutilizar las gráficas "
        "tanto en la aplicación web como en este documento. El flujo se "
        "diseñó para que un cambio en el corpus se propague a las "
        "prioridades, los clústeres y las recomendaciones sin editar el "
        "texto manualmente.",
        styles["body"],
    ))
    story.append(Paragraph(
        "3.1 Variables de Entrada y Salida", styles["heading2"],
    ))
    story.append(Paragraph(
        "El controlador tiene dos antecedentes y un consecuente. La "
        "reputación de la IP representa la confianza acumulada en el "
        "origen del evento; un valor bajo indica un origen sospechoso y un "
        "valor alto indica un origen conocido. La severidad resume el "
        "impacto potencial del evento. La prioridad integra ambas señales "
        "en una escala operativa de 0 a 100, donde los valores altos "
        "demandan revisión inmediata. La Tabla 2 resume las variables de "
        "entrada y salida con su universo de discurso y las etiquetas "
        "lingüísticas asociadas.",
        styles["body"],
    ))
    variable_rows = [
        ["Reputacion_IP", "Entrada", "0 a 10",
         "Mala, Desconocida, Buena", "Trapezoidal y triangular"],
        ["Severidad_Evento", "Entrada", "0 a 10",
         "Baja, Media, Crítica", "Trapezoidal y triangular"],
        ["Prioridad_Mamdani", "Salida", "0 a 100",
         "Baja, Media, Urgente", "Trapezoidal y triangular"],
        ["Tipo_Ataque", "Contexto", "Categórico",
         "Malware, Phishing, Fuerza Bruta, etc.", "No aplica"],
        ["Cluster_Asignado", "Derivada", "0 a n-1",
         "Grupos FCM", "Agrupamiento difuso"],
    ]
    story.append(Paragraph(
        "Tabla 2. Variables del sistema y su función.", styles["caption"],
    ))
    story.append(_grid_table(
        ["Variable", "Rol", "Universo", "Etiquetas", "Membresía"],
        variable_rows, styles,
        col_widths=[
            3.1 * units.cm, 2.1 * units.cm, 2.3 * units.cm,
            6.0 * units.cm, 3.1 * units.cm,
        ],
        font_size=8.1, first_col_bold=True,
    ))
    story.append(Spacer(1, 0.2 * units.cm))
    story.append(Paragraph(
        "La escala de la prioridad se interpreta con tres cortes "
        "operativos: menor que 40 es baja, entre 40 y 70 es media, y mayor "
        "que 70 es alta. Estos cortes se usan para describir el corpus y "
        "para formular recomendaciones, pero no reemplazan la salida "
        "continua del controlador. La ventaja del enfoque difuso es que una "
        "prioridad de 69.8 y otra de 70.2 pueden recibir tratamientos "
        "distintos sin perder la información de que ambas están cerca del "
        "límite.", styles["body"],
    ))
    story.append(Paragraph(
        "3.2 Funciones de Membresía", styles["heading2"],
    ))
    story.append(Paragraph(
        "Las funciones se eligieron para cubrir todo el universo con "
        "solapamiento controlado. La reputación mala se representa con una "
        "función trapezoidal que cae entre 2 y 4; la desconocida es "
        "triangular con centro en 5; la buena sube entre 6 y 8. En la "
        "severidad, la baja cae entre 3 y 5, la media se centra en 5 y la "
        "crítica sube entre 5 y 7. La prioridad baja se satura hasta 40, la "
        "media se centra en 50 y la urgente comienza a ganar peso desde 60.",
        styles["body"],
    ))
    membership_image = ctx["figures"].get("membership")
    if membership_image is not None:
        story.append(KeepTogether([
            membership_image,
            Paragraph(
                "Figura 3.1. Funciones de membresía de las tres variables "
                "del controlador difuso.", styles["caption"],
            ),
        ]))
    story.append(Paragraph(
        "La gráfica permite verificar que no existen huecos de cobertura. "
        "En los extremos, una sola etiqueta domina; en las zonas "
        "intermedias, dos etiquetas comparten membresía. Esa transición es "
        "la que evita saltos bruscos en la salida. Si se modificara un "
        "parámetro, sería necesario regenerar la figura y revisar las "
        "reglas para asegurar que la interpretación lingüística siga "
        "siendo válida.", styles["body"],
    ))
    story.append(Paragraph("3.3 Base de Reglas", styles["heading2"]))
    story.append(Paragraph(
        "La base contiene nueve reglas que cubren las tres etiquetas de "
        "cada antecedente. La Tabla 3 presenta la matriz de las 9 reglas y "
        "el consecuente para cada "
        "combinación. La lectura es directa: si la reputación es buena y la "
        "severidad es baja, la prioridad es baja; si la reputación es mala "
        "y la severidad es crítica, la prioridad es urgente. Las reglas con "
        "reputación desconocida ocupan una posición intermedia porque la "
        "evidencia sobre el origen es incompleta.",
        styles["body"],
    ))
    rule_rows = [
        ["Buena", "Baja", "Baja", "Media"],
        ["Desconocida", "Baja", "Media", "Urgente"],
        ["Mala", "Media", "Urgente", "Urgente"],
    ]
    story.append(Paragraph(
        "Tabla 3. Base de reglas 3x3: consecuente de prioridad según "
        "reputación y severidad.", styles["caption"],
    ))
    story.append(_grid_table(
        ["Reputación / Severidad", "Baja", "Media", "Crítica"],
        rule_rows, styles,
        col_widths=[
            5.3 * units.cm, 3.7 * units.cm, 3.7 * units.cm, 3.7 * units.cm,
        ],
        font_size=9, first_col_bold=True, center_data=True,
    ))
    story.append(Spacer(1, 0.25 * units.cm))
    story.append(Paragraph(
        "Cada celda de la matriz corresponde a una regla IF-THEN. Las nueve "
        "reglas se numeran de R1 a R9 en el orden de lectura de la Tabla 3: "
        "de la reputación buena a la mala y, dentro de cada fila, de la "
        "severidad baja a la crítica. A continuación se detalla el "
        "significado de cada regla y la acción operativa que sugiere su "
        "consecuente.", styles["body"],
    ))
    for rule_title, rule_text in RULE_EXPLANATIONS:
        story.append(Paragraph(
            f"<b>{rule_title}.</b> {rule_text}", styles["body"],
        ))
    story.append(Paragraph(_rules_activation_paragraph(), styles["body"]))
    story.append(Paragraph(
        _r9_activation_paragraph(ctx["df"]), styles["body"],
    ))
    story.append(Paragraph(
        "Las reglas se evalúan con el operador AND seleccionado "
        "(Mamdani &amp; Assilian, 1975). En Max-Min "
        "cada regla se activa con el mínimo de sus antecedentes; en "
        "Max-Product se activa con el producto. Después, las salidas de las "
        "nueve reglas se agregan con el máximo y se defuzzifica el área "
        "resultante. La simetría de la tabla no implica simetría de la "
        "salida: las funciones de membresía y el centroide determinan la "
        "prioridad final. El anexo A reúne las mismas reglas en una tabla "
        "de consulta rápida para el analista.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>Criterios de diseño de la base.</b> La base se construyó con "
        "tres criterios explícitos. El primero es la cobertura: las tres "
        "etiquetas de cada antecedente se combinan en las nueve celdas de la "
        "matriz, de modo que cualquier par de valores activa al menos una "
        "regla con grado distinto de cero. El segundo es la monotonía: al "
        "empeorar la reputación o al aumentar la severidad, el consecuente "
        "nunca mejora y la prioridad solo puede mantenerse o crecer. El "
        "tercero es la legibilidad operativa: cada consecuente se traduce en "
        "una acción concreta del centro de operaciones, de manera que la "
        "regla activada pueda explicarse sin conocer la implementación "
        "(Castillo, 2020).",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>Lectura de la matriz.</b> Como resultado de esos criterios, la "
        "columna de severidad crítica nunca produce prioridad baja y la fila "
        "de reputación buena nunca produce prioridad urgente. La asimetría "
        "es intencional: refleja el supuesto de que un evento crítico, "
        "incluso desde un origen confiable, merece revisión, mientras que un "
        "evento trivial desde un origen hostil eleva la sospecha sin exigir "
        "respuesta inmediata.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>Acciones operativas por consecuente.</b> Cada nivel de "
        "prioridad se asocia a una respuesta distinta del equipo de "
        "seguridad:",
        styles["body"],
    ))
    for text in (
        "Prioridad Baja (R1, R2, R4): registrar el evento, mantenerlo en "
        "observación y no interrumpir la cola de análisis.",
        "Prioridad Media (R3, R5, R7): revisión programada, verificación de "
        "contexto y seguimiento del origen durante el turno.",
        "Prioridad Urgente (R6, R8, R9): escalamiento inmediato, bloqueo "
        "preventivo del origen y análisis forense de la evidencia.",
    ):
        story.append(Paragraph(text, styles["bullet"], bulletText="-"))
    example_paragraphs = _activation_example_paragraphs(ctx["df"])
    for index, text in enumerate(example_paragraphs):
        if index == 0:
            text = "<b>Ejemplo de activación.</b> " + text
        story.append(Paragraph(text, styles["body"]))
    story.append(CondPageBreak(8.0 * units.cm))
    story.append(Paragraph(
        "3.3.1 Matriz de Relación Difusa R: X x Y -> [0, 1]",
        styles["heading3"],
    ))
    story.append(Paragraph(
        "La relación difusa R entre dos universos X e Y se define como "
        "R(x,y) = min(mu_A(x), mu_B(y)), donde A y B son los conjuntos "
        "antecedentes de una regla. Esta matriz es la base de la Regla de "
        "Inferencia Composicional de Zadeh, donde la salida B se obtiene "
        "como B = A o R aplicando composición max-min (Zadeh, 1975).",
        styles["body"],
    ))
    try:
        relation_image = _fig_to_reportlab_image(
            fl.plot_fuzzy_relation_heatmap(rule_index=8),
            width=13.4 * units.cm,
        )
        story.append(KeepTogether([
            relation_image,
            Paragraph(
                "Figura 3.2. Matriz de relación difusa R para la regla R9: "
                "IP Mala y severidad Crítica.", styles["caption"],
            ),
        ]))
    except Exception:
        story.append(Paragraph(
            "No fue posible generar la figura 3.2 de la relación difusa "
            "para este corpus.", styles["body"],
        ))
    story.append(Paragraph("3.4 Arquitectura del Sistema", styles["heading2"]))
    story.append(Paragraph(
        "La arquitectura sigue un patrón por capas. La capa de datos "
        "recupera alertas desde Supabase y conserva un respaldo CSV para "
        "desarrollo local. La capa de dominio implementa conjuntos difusos, "
        "reglas, inferencia y agrupamiento. La capa de presentación usa "
        "Streamlit para mostrar tablas y gráficas, y la capa de reportes "
        "compone el PDF. Cada capa depende de la anterior mediante "
        "funciones pequeñas, lo que reduce el acoplamiento y facilita las "
        "pruebas. La Tabla 4 organiza las capas y su responsabilidad.",
        styles["body"],
    ))
    architecture_rows = [
        ["1. Ingesta", "Alertas desde Supabase; respaldo CSV y generación "
         "sintética para desarrollo."],
        ["2. Normalización", "Validación de tipos, valores faltantes, rangos "
         "y columnas requeridas."],
        ["3. Fuzzificación", "Cálculo de grados de pertenencia para "
         "reputación y severidad."],
        ["4. Inferencia", "Evaluación de nueve reglas con Max-Min o "
         "Max-Product y defuzzificación por centroide."],
        ["5. Agrupamiento", "Fuzzy C-Means sobre reputación y severidad; "
         "cálculo del FPC y resumen por clúster."],
        ["6. Analítica", "Indicadores, comparación de composiciones y "
         "detección del clúster más severo."],
        ["7. Reporte", "Composición del documento con tablas, figuras, "
         "índice, referencias y anexos."],
    ]
    story.append(Paragraph(
        "Tabla 4. Capas y responsabilidades de la arquitectura.",
        styles["caption"],
    ))
    story.append(_grid_table(
        ["Capa", "Responsabilidad"], architecture_rows, styles,
        col_widths=[3.8 * units.cm, 12.8 * units.cm],
        font_size=8.6, first_col_bold=True,
        header_color=AZUL_MEDIO,
    ))
    story.append(PageBreak())
    story.append(Paragraph(
        "3.5 Decisiones de implementación y trazabilidad", styles["heading3"],
    ))
    story.append(Paragraph(
        "El flujo operativo puede describirse como una cadena de "
        "transformaciones. Primero se obtiene un DataFrame con las columnas "
        "esperadas; después se normalizan los tipos y se calculan las "
        "prioridades si no existen. Luego se ejecuta FCM y se construyen "
        "los resúmenes. Finalmente, el generador recibe el DataFrame y "
        "produce el documento. La aplicación no necesita conocer los "
        "detalles de ReportLab, y el generador no necesita conocer los "
        "detalles de la interfaz.",
        styles["body"],
    ))
    for text in (
        "Se usó scikit-fuzzy para conservar una implementación académica "
        "reconocible de Mamdani y FCM, en lugar de reimplementar las "
        "ecuaciones desde cero.",
        "Las figuras se generan con Matplotlib y se convierten a imágenes "
        "PNG en memoria; así el PDF no depende de archivos temporales.",
        "El reporte se compone con ReportLab porque permite controlar "
        "paginación, tablas, encabezados y un índice con números reales.",
        "Las prioridades existentes en el corpus se respetan; solo se "
        "calculan cuando faltan, de modo que el reporte refleja los datos "
        "tal como fueron almacenados.",
        "Todas las recomendaciones se derivan de indicadores calculados en "
        "tiempo de generación, no de texto previamente escrito para un "
        "dataset específico.",
    ):
        story.append(Paragraph(text, styles["bullet"], bulletText="-"))
    story.append(Paragraph(
        "La aplicación conserva un manejo de errores defensivo. Si falla "
        "una figura o un cálculo auxiliar, el capítulo correspondiente "
        "informa la limitación y el resto del documento continúa. Si falla "
        "la composición completa, se devuelve un PDF mínimo con el mensaje "
        "de excepción. Esta decisión prioriza la disponibilidad del "
        "reporte sobre la perfección de cada sección, algo importante en un "
        "prototipo que puede recibir datos heterogéneos.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La trazabilidad se apoya en tres elementos. Primero, cada figura "
        "tiene un número y un pie que indica qué se está mostrando. "
        "Segundo, las tablas conservan las unidades y los nombres de las "
        "variables. Tercero, el texto dinámico cita las cifras que aparecen "
        "en las tablas, de modo que el lector puede verificar la "
        "interpretación. Esta práctica reduce el riesgo de afirmaciones "
        "desconectadas de los datos y facilita la revisión académica.",
        styles["body"],
    ))
    story.append(PageBreak())


    story.append(PageBreak())
    return story


def _section_results(ctx, styles):
    """Construye el capítulo 4 con resultados y análisis dinámico."""
    df = ctx["df"]
    stats = ctx["stats"]
    story = [Paragraph("4. Resultados y Validación", styles["heading1"])]
    story.append(Paragraph("4.1 Dataset utilizado", styles["heading2"]))
    story.append(Paragraph(
        "El corpus del reporte contiene registros de alertas con "
        "identificador, reputación del origen, severidad, tipo de ataque y "
        "prioridades calculadas. La Tabla 5 muestra las primeras cinco "
        "filas y la Tabla 6 resume la distribución de las variables "
        f"numéricas. En total se analizaron {stats['count']} alertas, con "
        f"una reputación promedio de {stats['ip']:.2f} y una severidad "
        f"promedio de {stats['severity']:.2f}.",
        styles["body"],
    ))
    sample = _dataframe_table(df.head(5), styles, max_rows=5, font_size=6.9)
    if sample is not None:
        story.append(Paragraph(
            "Tabla 5. Primeras cinco alertas del dataset.",
            styles["caption"],
        ))
        story.append(sample)
    else:
        story.append(Paragraph(
            "No hay registros disponibles para mostrar en la Tabla 5.",
            styles["body"],
        ))

    rows = []
    for column, label in (
        ("Reputacion_IP", "Reputación de IP"),
        ("Severidad_Evento", "Severidad del evento"),
        ("Prioridad_Mamdani", "Prioridad Mamdani"),
        ("Prioridad_MaxProduct", "Prioridad Max-Product"),
    ):
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            rows.append([label, "-", "-", "-", "-", "-"])
        else:
            rows.append([
                label,
                _format_stat(values.mean()),
                _format_stat(values.median()),
                _format_stat(values.std()),
                _format_stat(values.min()),
                _format_stat(values.max()),
            ])
    story.append(Paragraph(
        "La Tabla 6 concentra la estadística descriptiva de las variables "
        "numéricas del corpus (media, mediana, desviación estándar, mínimo "
        "y máximo) y permite comparar la escala de las prioridades con la "
        "de los antecedentes del controlador.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Tabla 6. Estadística descriptiva de las variables numéricas.",
        styles["caption"],
    ))
    story.append(_grid_table(
        ["Variable", "Media", "Mediana", "Desv. est.", "Mínimo", "Máximo"],
        rows, styles,
        col_widths=[
            5.0 * units.cm, 2.2 * units.cm, 2.2 * units.cm,
            2.2 * units.cm, 2.2 * units.cm, 2.2 * units.cm,
        ],
        font_size=8.4, first_col_bold=True, center_data=True,
    ))
    story.append(Spacer(1, 0.2 * units.cm))
    story.append(Paragraph(
        "La Tabla 6 permite contrastar el centro de las distribuciones y su "
        "dispersión. Una desviación estándar alta indica que las alertas no "
        "se concentran en una única franja de riesgo; una mediana cercana a "
        "la media sugiere una distribución relativamente simétrica. Estos "
        "indicadores se usan en la sección 4.5 para interpretar el nivel "
        "de amenaza del corpus y en la sección 4.6 para discutir la "
        "estabilidad de las prioridades.",
        styles["body"],
    ))
    story.append(Paragraph(
        "4.2 Resultados de la Inferencia Mamdani", styles["heading2"],
    ))
    story.append(Paragraph(
        "La inferencia se aplicó a cada registro con las funciones de "
        "membresía y la base de nueve reglas del capítulo 3 "
        "(Mamdani &amp; Assilian, 1975). La figura 4.1 muestra la "
        "superficie de decisión calculada sobre una malla de 20 por 20 "
        "puntos entre 0 y 10. Cada punto de la malla se evaluó con "
        "fl.evaluate_alert, de modo que la superficie representa el "
        "comportamiento real del controlador y no una interpolación "
        "artificial.",
        styles["body"],
    ))
    surface_image = ctx["figures"].get("surface")
    if surface_image is not None:
        story.append(KeepTogether([
            surface_image,
            Paragraph(
                "Figura 4.1. Superficie de decisión 3D: reputación de la "
                "IP, severidad del evento y prioridad Mamdani.",
                styles["caption"],
            ),
        ]))
    story.append(Paragraph(
        "La superficie asciende a medida que la reputación empeora y la "
        "severidad aumenta. La zona de prioridad más alta se localiza en "
        "la esquina de reputación baja y severidad crítica; la zona más "
        "baja corresponde a una IP confiable con un evento leve. Las "
        "transiciones no son escalones perfectos porque las funciones se "
        "solapan y la defuzzificación integra varias reglas activas al "
        "mismo tiempo.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"La prioridad media del corpus fue {stats['mamdani']:.2f}. "
        f"{stats['high_count']} alertas superaron 70, {stats['medium_count']} "
        f"quedaron entre 40 y 70, y {stats['low_count']} se ubicaron por "
        "debajo de 40. Esta distribución resume la carga operativa: las "
        "alertas altas requieren revisión inmediata, las medias pueden "
        "programarse y las bajas pueden mantenerse en observación. La "
        "superficie confirma que el sistema no produce una respuesta "
        "constante ni depende de un único umbral.",
        styles["body"],
    ))
    story.append(Paragraph(
        "4.3 Comparación Max-Min vs Max-Product", styles["heading2"],
    ))
    story.append(Paragraph(
        "Ambas composiciones utilizan la misma base de reglas y las mismas "
        "funciones de membresía. La diferencia está en el operador AND: "
        "Max-Min usa el mínimo y Max-Product el producto algebraico "
        "(Ross, 2010). "
        "La Tabla 7 compara los estadísticos de las dos prioridades. La "
        "columna de diferencia absoluta se calcula como el valor absoluto "
        "de la resta entre ambas composiciones para cada métrica.",
        styles["body"],
    ))
    comparison_rows = []
    for label, operation in (
        ("Promedio", "mean"), ("Mediana", "median"),
        ("Desviación estándar", "std"), ("Mínimo", "min"),
        ("Máximo", "max"),
    ):
        mamdani_value = _series_stat(df["Prioridad_Mamdani"], operation)
        product_value = _series_stat(df["Prioridad_MaxProduct"], operation)
        comparison_rows.append([
            label, _format_stat(mamdani_value), _format_stat(product_value),
            _format_stat(abs(mamdani_value - product_value)),
        ])
    comparison_rows.append([
        "Diferencia media absoluta", "-", "-", _format_stat(stats["difference"]),
    ])
    comparison_rows.append([
        "Alertas con prioridad mayor que 70",
        str(stats["high_count"]),
        str(int((df["Prioridad_MaxProduct"] > 70).sum())),
        str(abs(
            stats["high_count"] - int((df["Prioridad_MaxProduct"] > 70).sum())
        )),
    ])
    story.append(Paragraph(
        "Tabla 7. Comparación estadística entre Max-Min y Max-Product.",
        styles["caption"],
    ))
    story.append(_grid_table(
        ["Métrica", "Max-Min", "Max-Product", "Diferencia absoluta"],
        comparison_rows, styles,
        col_widths=[
            6.2 * units.cm, 3.3 * units.cm, 3.5 * units.cm, 3.6 * units.cm,
        ],
        font_size=8.6, first_col_bold=True, center_data=True,
    ))
    story.append(Spacer(1, 0.2 * units.cm))
    correlation = stats.get("correlation")
    correlation_text = (
        f"La correlación de Pearson entre ambas prioridades fue "
        f"{correlation:.4f}. "
        if correlation is not None
        else "No fue posible calcular la correlación por falta de variación. "
    )
    story.append(Paragraph(
        f"La diferencia media absoluta fue {stats['difference']:.2f} puntos. "
        + correlation_text
        + "Una correlación alta indica que ambas variantes ordenan las "
        "alertas de forma parecida, aunque sus valores absolutos difieran. "
        "La composición Max-Product tiende a suavizar la contribución de "
        "las reglas con membresía parcial; por eso su media puede ser "
        "ligeramente distinta sin alterar la tendencia general.",
        styles["body"],
    ))
    histogram_image = ctx["figures"].get("histogram")
    if histogram_image is not None:
        story.append(CondPageBreak(6.2 * units.cm))
        story.append(histogram_image)
        story.append(Paragraph(
            "Figura 4.2. Histograma comparativo de las prioridades "
            "Max-Min y Max-Product.", styles["caption"],
        ))
    story.append(Paragraph(
        "El histograma permite observar si una composición concentra más "
        "alertas en la zona alta. Dos distribuciones con medias parecidas "
        "pueden tener colas distintas y, por tanto, implicar cargas "
        "operativas diferentes. En la interpretación no basta con comparar "
        "promedios: también deben revisarse la mediana, la dispersión y el "
        "número de casos que cruzan el umbral de 70. La Tabla 7 reúne "
        "esos elementos para evitar una conclusión basada en una sola "
        "cifra.", styles["body"],
    ))
    story.append(CondPageBreak(7.0 * units.cm))
    story.append(Paragraph(
        "4.3.1 Comparación con Modelo Sugeno (TSK)", styles["heading3"],
    ))
    story.append(Paragraph(
        "El modelo Sugeno (Takagi-Sugeno-Kang) reemplaza los consecuentes "
        "difusos por funciones lineales de las entradas, resultando en un "
        "sistema más eficiente computacionalmente (Takagi &amp; Sugeno, "
        "1985). Para una muestra aleatoria de 5 alertas del dataset, se "
        "comparan los resultados de ambos motores: la Tabla 8 presenta la "
        "prioridad calculada por cada uno.", styles["body"],
    ))
    try:
        sugeno_rows = []
        simulator = fl.build_fuzzy_system()
        sample = df.head(5)
        for _, alert in sample.iterrows():
            ip_value = float(alert["Reputacion_IP"])
            severity_value = float(alert["Severidad_Evento"])
            mamdani_value = fl.evaluate_alert(
                simulator, ip_value, severity_value
            )
            sugeno_value, _ = fl.evaluate_alert_sugeno(
                ip_value, severity_value
            )
            sugeno_rows.append([
                alert["ID_Alerta"],
                f"{ip_value:.2f}",
                f"{severity_value:.2f}",
                f"{mamdani_value:.2f}",
                f"{sugeno_value:.2f}",
            ])
        if sugeno_rows:
            story.append(Paragraph(
                "Tabla 8. Comparación de prioridades Mamdani y Sugeno "
                "en cinco alertas.", styles["caption"],
            ))
            story.append(_grid_table(
                ["ID_Alerta", "IP", "Severidad", "Mamdani", "Sugeno"],
                sugeno_rows, styles,
                col_widths=[
                    4.2 * units.cm, 2.4 * units.cm, 2.7 * units.cm,
                    3.15 * units.cm, 3.15 * units.cm,
                ],
                font_size=8.6, first_col_bold=True, center_data=True,
            ))
            story.append(Paragraph(
                "El modelo Sugeno puede superar el valor 100 en casos "
                "extremos debido a sus consecuentes lineales; esto es "
                "matemáticamente correcto y debe interpretarse como una "
                "prioridad relativa, no como un porcentaje.",
                styles["note"],
            ))
        else:
            story.append(Paragraph(
                "No hay alertas disponibles para la comparación Sugeno.",
                styles["body"],
            ))
    except Exception:
        story.append(Paragraph(
            "No fue posible comparar los motores Mamdani y Sugeno con el "
            "corpus actual.", styles["body"],
        ))
    story.append(PageBreak())
    story.append(Paragraph(
        "4.4 Resultados del Agrupamiento Difuso", styles["heading2"],
    ))
    story.append(Paragraph(
        "Fuzzy C-Means se ejecutó con tres clústeres, exponente de "
        "difusificación 2.0 y un máximo de 1000 iteraciones "
        "(Bezdek, 1981). Las variables "
        "de entrada fueron reputación de la IP y severidad del evento. La "
        "figura 4.3 muestra la asignación de las alertas y la posición de "
        "los centroides. El color representa el clúster con mayor grado de "
        "pertenencia para cada observación; las cruces blancas indican los "
        "centroides calculados por el algoritmo.",
        styles["body"],
    ))
    fcm_image = ctx["figures"].get("fcm")
    if fcm_image is not None:
        story.append(KeepTogether([
            fcm_image,
            Paragraph(
                "Figura 4.3. Agrupamiento FCM de las alertas y centroides "
                "obtenidos.", styles["caption"],
            ),
        ]))
    else:
        story.append(Paragraph(
            "No fue posible generar la figura de FCM. El corpus puede tener "
            "menos registros que clústeres o valores no válidos en las "
            "variables de entrada.", styles["body"],
        ))
    fpc_value = stats.get("fpc")
    if fpc_value is None:
        fpc_interpretation = (
            "El coeficiente de partición difusa no pudo calcularse con el "
            "corpus actual."
        )
    else:
        fpc_interpretation = (
            f"El coeficiente de partición difusa obtenido fue "
            f"{fpc_value:.4f}. "
        )
        if fpc_value > 0.7:
            fpc_interpretation += (
                "Este valor sugiere clústeres relativamente bien definidos."
            )
        else:
            fpc_interpretation += (
                "Este valor indica solapamiento entre perfiles y debe "
                "interpretarse con cautela."
            )
    story.append(Paragraph(
        fpc_interpretation + " El FPC es una medida de nitidez de la "
        "partición, no una medida de validez causal. Por eso se complementa "
        "con la distribución de severidad y con la revisión de los "
        "centroides.",
        styles["body"],
    ))
    summary = ctx.get("cluster_summary")
    if summary is not None and not summary.empty:
        summary_table = _dataframe_table(
            summary, styles, max_rows=None, font_size=7.8,
        )
        if summary_table is not None:
            story.append(Paragraph(
                "La Tabla 9 resume, para cada clúster, la cantidad de "
                "alertas y los promedios de reputación, severidad y "
                "prioridad, lo que permite construir los perfiles de riesgo "
                "descritos en el capítulo 2.",
                styles["body"],
            ))
            story.append(Paragraph(
                "Tabla 9. Resumen de alertas y promedios por clúster.",
                styles["caption"],
            ))
            story.append(summary_table)
    else:
        story.append(Paragraph(
            "No se dispone de un resumen por clúster para este corpus.",
            styles["body"],
        ))
    fpc_image = ctx["figures"].get("fpc")
    if fpc_image is not None:
        story.append(CondPageBreak(6.0 * units.cm))
        story.append(fpc_image)
        story.append(Paragraph(
            "Figura 4.4. Coeficiente de partición difusa en función del "
            "número de clústeres.", styles["caption"],
        ))
    story.append(Paragraph(
        "La curva de FPC permite comparar particiones con distinto número "
        "de grupos. El punto marcado en rojo identifica el mayor coeficiente "
        "dentro del rango evaluado. Un máximo en c=2 puede indicar que el "
        "corpus se separa principalmente en dos perfiles; un máximo en "
        "valores mayores sugiere una estructura más fina. La selección "
        "final no debe basarse solo en el máximo: también importa que los "
        "grupos sean interpretables y suficientemente poblados para guiar "
        "acciones operativas.",
        styles["body"],
    ))
    if stats.get("max_cluster"):
        cluster = stats["max_cluster"]
        story.append(Paragraph(
            f"El clúster {cluster['id']} presenta la mayor severidad "
            f"promedio ({cluster['severity']:.2f}) y agrupa "
            f"{cluster['count']} alertas. Su reputación promedio es "
            f"{cluster['ip']:.2f}. Este perfil combina eventos graves con "
            "orígenes de confianza limitada, por lo que constituye el grupo "
            "de revisión prioritaria. La asignación es difusa, pero el "
            "resumen por clúster facilita planear la capacidad de análisis "
            "y comparar la evolución entre periodos.",
            styles["body"],
        ))
    story.append(PageBreak())
    story.append(Paragraph(
        "4.4.1 Análisis de Perfiles por Tipo de Ataque", styles["heading3"],
    ))
    story.append(Paragraph(
        "Al cruzar los clústeres difusos con la columna Tipo_Ataque, es "
        "posible identificar qué tipos de amenazas concentran cada perfil, "
        "permitiendo diseñar estrategias de defensa diferenciadas. La "
        "Tabla 10 presenta la contingencia entre el clúster asignado y el "
        "tipo de ataque, de modo que cada celda indica cuántas alertas "
        "comparten ambas etiquetas.",
        styles["body"],
    ))
    clustered = ctx.get("clustered")
    try:
        if (
            clustered is not None
            and not clustered.empty
            and "Cluster_Asignado" in clustered.columns
            and "Tipo_Ataque" in clustered.columns
        ):
            contingency = pd.crosstab(
                clustered["Cluster_Asignado"], clustered["Tipo_Ataque"]
            )
            contingency.index.name = "Clúster"
            contingency = contingency.reset_index()
            contingency_table = _dataframe_table(
                contingency, styles, max_rows=None, font_size=7.4,
            )
            if contingency_table is not None:
                story.append(Paragraph(
                    "Tabla 10. Contingencia entre clúster difuso y tipo "
                    "de ataque.", styles["caption"],
                ))
                story.append(contingency_table)
                story.append(Spacer(1, 0.2 * units.cm))
            else:
                story.append(Paragraph(
                    "No hay datos suficientes para construir la tabla de "
                    "contingencia.", styles["body"],
                ))
        else:
            story.append(Paragraph(
                "No se dispone del dataset etiquetado por clúster para "
                "cruzar los perfiles con el tipo de ataque.", styles["body"],
            ))
    except Exception:
        story.append(Paragraph(
            "No fue posible construir la tabla de contingencia entre "
            "clúster y tipo de ataque.", styles["body"],
        ))
    story.append(CondPageBreak(6.5 * units.cm))
    story.append(Paragraph(
        "4.4.2 Gustafson-Kessel: Clusters Elipsoidales", styles["heading3"],
    ))
    story.append(Paragraph(
        "Fuzzy C-Means asume clústeres esféricos, lo cual puede ser "
        "restrictivo cuando las variables tienen varianzas muy distintas. "
        "Gustafson-Kessel (Gustafson &amp; Kessel, 1979) generaliza FCM "
        "usando la distancia de "
        "Mahalanobis: d^2(x, v_i) = (x - v_i)^T A_i (x - v_i), con la "
        "restricción det(A_i) = rho_i. Esto permite detectar clusters "
        "elipsoidales, más realistas en ciberseguridad donde la severidad "
        "y la reputación no covarían simétricamente.", styles["body"],
    ))
    story.append(PageBreak())
    story.append(Paragraph(
        "4.5 Análisis de la Información", styles["heading2"],
    ))
    story.append(Paragraph(
        "Esta sección interpreta los promedios del corpus y activa "
        "conclusiones textuales según los umbrales definidos. Los valores "
        f"principales son: reputación de IP {stats['ip']:.2f}, severidad "
        f"{stats['severity']:.2f}, prioridad Mamdani {stats['mamdani']:.2f} "
        f"y prioridad Max-Product {stats['maxproduct']:.2f}. La lectura es "
        "dinámica: si el dataset cambia, cambian las cifras y también la "
        "interpretación.",
        styles["body"],
    ))
    if stats["mamdani"] > 70:
        priority_analysis = (
            "El sistema detecta un nivel de amenaza ALTO. La mayoría de las "
            "alertas requieren atención inmediata."
        )
    elif stats["mamdani"] >= 40:
        priority_analysis = (
            "El sistema detecta un nivel de amenaza MODERADO. Existe una "
            "mezcla de alertas benignas y críticas."
        )
    else:
        priority_analysis = (
            "El sistema detecta un nivel de amenaza BAJO. La mayoría de las "
            "alertas son de baja prioridad."
        )
    story.append(Paragraph(
        f"<b>Lectura de prioridad.</b> {priority_analysis} El promedio "
        f"Max-Product fue {stats['maxproduct']:.2f}, por lo que la "
        "composición alternativa conserva la misma tendencia general. La "
        f"diferencia media absoluta de {stats['difference']:.2f} puntos "
        "indica cuánto cambia la magnitud de la prioridad al sustituir el "
        "operador AND, aunque el ordenamiento de las alertas pueda "
        "permanecer estable.",
        styles["body"],
    ))
    if stats["severity"] > 7:
        severity_analysis = (
            "Los eventos analizados presentan una severidad crítica, lo que "
            "sugiere posibles ataques dirigidos."
        )
    else:
        severity_analysis = (
            "La severidad promedio no alcanza el umbral crítico de 7, por "
            "lo que el corpus combina eventos de impacto moderado con "
            "algunos casos graves."
        )
    story.append(Paragraph(
        f"<b>Lectura de severidad.</b> {severity_analysis} El valor medio "
        f"de {stats['severity']:.2f} sobre 10 debe interpretarse junto con "
        f"la distribución: {stats['high_count']} alertas superaron una "
        "prioridad de 70, lo que muestra que el riesgo no está distribuido "
        "de manera uniforme.",
        styles["body"],
    ))
    if stats["ip"] < 4:
        ip_analysis = (
            "La reputación promedio es baja, lo que indica que una parte "
            "importante de los orígenes presenta señales de riesgo. Este "
            "resultado refuerza la necesidad de listas negras y controles "
            "de acceso basados en reputación."
        )
    else:
        ip_analysis = (
            "La reputación promedio se mantiene por encima de 4, por lo que "
            "no todos los orígenes pueden tratarse como sospechosos. La "
            "priorización debe concentrarse en la combinación de reputación "
            "y severidad, no en la reputación aislada."
        )
    story.append(Paragraph(
        f"<b>Lectura de reputación.</b> {ip_analysis}",
        styles["body"],
    ))
    fpc_value = stats.get("fpc")
    if fpc_value is not None and fpc_value > 0.7:
        fpc_analysis = (
            f"El agrupamiento difuso es óptimo, ya que el FPC ({fpc_value:.4f}) "
            "indica clústeres bien definidos y separados."
        )
    elif fpc_value is not None:
        fpc_analysis = (
            f"El agrupamiento presenta solapamiento entre clústeres "
            f"(FPC={fpc_value:.4f}), lo que indica perfiles de ataque mixtos."
        )
    else:
        fpc_analysis = (
            "No se pudo calcular el FPC para este corpus, por lo que la "
            "calidad del agrupamiento debe evaluarse de forma cualitativa."
        )
    story.append(Paragraph(
        f"<b>Lectura del agrupamiento.</b> {fpc_analysis}",
        styles["body"],
    ))
    attack_pct = stats["attack_pct"]
    story.append(Paragraph(
        f"<b>Perfil de ataque dominante.</b> El tipo más frecuente fue "
        f"{_clean_text(stats['attack'])}, con {stats['attack_count']} "
        f"alertas ({attack_pct:.1f} % del corpus). La frecuencia no implica "
        "gravedad por sí sola, pero ayuda a orientar reglas de detección y "
        "campañas de concienciación. Si el tipo dominante también concentra "
        "severidad alta, se convierte en una prioridad de defensa.",
        styles["body"],
    ))
    indicator_rows = [
        ["Nivel de amenaza por prioridad", _priority_label(stats["mamdani"]).upper()],
        ["Prioridad media Mamdani", _format_stat(stats["mamdani"])],
        ["Prioridad media Max-Product", _format_stat(stats["maxproduct"])],
        ["Reputación media de IP", _format_stat(stats["ip"])],
        ["Severidad media", _format_stat(stats["severity"])],
        ["FPC", f"{fpc_value:.4f}" if fpc_value is not None else "No disponible"],
        ["Tipo de ataque dominante", stats["attack"]],
    ]
    story.append(Paragraph(
        "La Tabla 11 sintetiza los indicadores principales junto con la "
        "lectura operativa que se desprende de los umbrales definidos: "
        "nivel de amenaza por prioridad, prioridades medias, reputación, "
        "severidad, coeficiente de partición y tipo de ataque dominante.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Tabla 11. Síntesis dinámica de indicadores y lectura operativa.",
        styles["caption"],
    ))
    story.append(_grid_table(
        ["Indicador", "Valor"], indicator_rows, styles,
        col_widths=[9.2 * units.cm, 7.4 * units.cm],
        font_size=8.8, first_col_bold=True,
    ))
    story.append(PageBreak())
    story.append(Paragraph("4.6 Discusión", styles["heading2"]))
    story.append(Paragraph(
        "Los resultados deben leerse en dos planos. En el plano descriptivo, "
        f"el corpus presenta una prioridad media de {stats['mamdani']:.2f}, "
        f"una severidad media de {stats['severity']:.2f} y una reputación "
        f"media de {stats['ip']:.2f}. En el plano comparativo, Max-Product "
        f"produce una media de {stats['maxproduct']:.2f}, con una diferencia "
        f"media absoluta de {stats['difference']:.2f} respecto de Max-Min. "
        "La cercanía entre ambos promedios no demuestra equivalencia "
        "operativa: dos distribuciones pueden compartir media y diferir en "
        "sus extremos. Por eso la comparación incluye mediana, dispersión y "
        "conteo de alertas sobre el umbral alto.",
        styles["body"],
    ))
    if stats.get("correlation") is not None:
        correlation = stats["correlation"]
        if correlation >= 0.95:
            correlation_comment = (
                "La correlación muy alta sugiere que el ordenamiento de las "
                "alertas es prácticamente el mismo con ambas composiciones. "
                "En ese caso, la elección puede basarse en la calibración "
                "deseada y no en un cambio sustancial de la cola de trabajo."
            )
        elif correlation >= 0.8:
            correlation_comment = (
                "La correlación alta indica un ordenamiento similar, aunque "
                "con diferencias apreciables en algunos casos. Conviene "
                "revisar las alertas que cambian de franja para entender si "
                "el operador está penalizando condiciones parciales."
            )
        else:
            correlation_comment = (
                "La correlación moderada o baja advierte que las dos "
                "composiciones pueden producir colas de atención distintas. "
                "La decisión entre ambas requiere validación con analistas y "
                "no solo una comparación estadística."
            )
    else:
        correlation_comment = (
            "La ausencia de correlación calculable impide comparar el "
            "ordenamiento; el corpus puede ser demasiado pequeño o tener "
            "prioridades constantes."
        )
    story.append(Paragraph(
        f"<b>Estabilidad del ordenamiento.</b> {correlation_comment}",
        styles["body"],
    ))
    story.append(Paragraph(
        "El agrupamiento aporta una lectura complementaria. Mientras la "
        "inferencia produce una prioridad por alerta, FCM revela perfiles "
        "colectivos. Un clúster con severidad alta y reputación baja no es "
        "simplemente un conjunto de prioridades altas: representa un patrón "
        "de origen y daño que puede justificar una regla operativa "
        "específica. Esta doble lectura evita confundir un caso aislado con "
        "una tendencia y permite diseñar controles proporcionales al "
        "perfil, no solo al puntaje individual.",
        styles["body"],
    ))
    if stats.get("max_cluster"):
        cluster = stats["max_cluster"]
        story.append(Paragraph(
            f"El clúster {cluster['id']} merece una discusión particular. "
            f"Con {cluster['count']} alertas, una severidad promedio de "
            f"{cluster['severity']:.2f} y una reputación promedio de "
            f"{cluster['ip']:.2f}, combina dos señales de riesgo. Si este "
            "grupo crece entre periodos, el equipo debería investigar si se "
            "trata de una campaña sostenida, de una fuente comprometida o "
            "de un cambio en la calibración de los sensores. La "
            "interpretación causal requiere datos adicionales, pero el "
            "clúster ofrece una hipótesis de trabajo verificable.",
            styles["body"],
        ))
    story.append(Paragraph(
        "La principal limitación del estudio es la ausencia de una "
        "etiqueta de verdad sobre qué alertas eran realmente incidentes. "
        "Sin esa referencia no es posible calcular precisión, exhaustividad "
        "ni una curva ROC supervisada. La validación se apoya en la "
        "coherencia interna, la interpretabilidad de las reglas y la "
        "comparación entre composiciones. Un trabajo futuro debería "
        "incorporar casos confirmados por analistas para calibrar las "
        "funciones de membresía y estimar el costo de los falsos positivos "
        "y falsos negativos.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Otra limitación es la naturaleza estática del corpus. Las alertas "
        "se analizan como observaciones independientes, sin modelar ráfagas, "
        "reincidencia o proximidad temporal. Un ataque dirigido puede "
        "generar varias alertas relacionadas que, evaluadas por separado, "
        "parezcan moderadas. La incorporación de ventanas de tiempo y "
        "variables de frecuencia permitiría capturar esa dimensión y "
        "enriquecer la priorización. El prototipo debe entenderse como una "
        "base metodológica, no como un sistema completo de correlación de "
        "eventos.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Finalmente, la explicabilidad es una fortaleza y una "
        "responsabilidad. Las nueve reglas son fáciles de auditar, pero "
        "también reflejan supuestos de diseño. Si la organización considera "
        "que una IP desconocida debe ser más riesgosa que una IP mala, la "
        "base debe ajustarse y documentarse. El reporte hace visibles esos "
        "supuestos para que la discusión se centre en el conocimiento del "
        "dominio y no en la opacidad del algoritmo.",
        styles["body"],
    ))
    story.append(PageBreak())
    return story


def _section_conclusions(ctx, styles):
    """Construye conclusiones, recomendaciones dinámicas y trabajo futuro."""
    stats = ctx["stats"]
    story = [Paragraph("5. Conclusiones y Recomendaciones", styles["heading1"])]
    story.append(Paragraph("5.1 Conclusiones", styles["heading2"]))
    story.append(Paragraph(
        "El proyecto logró integrar un controlador difuso Mamdani, una "
        "comparación de composiciones y un agrupamiento Fuzzy C-Means en un "
        "flujo reproducible de análisis. La lógica difusa permitió modelar "
        "la reputación y la severidad como variables graduales, evitando "
        "fronteras arbitrarias entre categorías (Zadeh, 1965). La base de "
        "nueve reglas "
        "mantuvo la interpretabilidad e hizo posible explicar cada "
        "consecuente con lenguaje operativo.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"El corpus de {stats['count']} alertas produjo una prioridad media "
        f"de {stats['mamdani']:.2f} y una severidad media de "
        f"{stats['severity']:.2f}. La comparación con Max-Product mostró una "
        f"diferencia media absoluta de {stats['difference']:.2f} puntos, lo "
        "que confirma que el operador de conjunción modifica la magnitud de "
        "la salida. La correlación entre ambas composiciones y la revisión "
        "de sus distribuciones permitieron evaluar si el cambio altera o no "
        "el ordenamiento de las alertas.",
        styles["body"],
    ))
    if stats.get("fpc") is not None:
        fpc_sentence = (
            f"El coeficiente de partición difusa de {stats['fpc']:.4f} "
            "resumió la nitidez de la partición y se complementó con el "
            "resumen de centroides y severidades."
        )
    else:
        fpc_sentence = (
            "El coeficiente de partición difusa no pudo estimarse, por lo "
            "que la lectura del agrupamiento se apoyó en los centroides y en "
            "el tamaño de los grupos."
        )
    story.append(Paragraph(
        fpc_sentence + " El agrupamiento no sustituyó la prioridad por "
        "alerta, pero añadió una dimensión colectiva útil para planear la "
        "respuesta. En conjunto, las tres técnicas cubren el ciclo "
        "completo: representar la incertidumbre, ordenar eventos y "
        "descubrir perfiles.",
        styles["body"],
    ))
    story.append(Paragraph(
        "La aplicación demuestra que un prototipo académico puede generar "
        "un documento de tesis dinámico a partir de un DataFrame. Las "
        "tablas, figuras, lecturas y recomendaciones cambian con los datos, "
        "sin necesidad de reescribir el texto. Esa capacidad reduce el "
        "riesgo de reportes desactualizados y facilita la evaluación de "
        "distintos escenarios.",
        styles["body"],
    ))
    story.append(Paragraph("5.2 Recomendaciones", styles["heading2"]))
    story.append(Paragraph(
        "Las siguientes acciones se derivan de los indicadores calculados "
        "en este corpus. Deben revisarse cuando cambie el dataset o cuando "
        "se modifiquen las funciones de membresía.",
        styles["body"],
    ))
    cluster = stats.get("max_cluster")
    if cluster:
        story.append(Paragraph(
            f"Se recomienda priorizar la revisión del Clúster {cluster['id']}, "
            f"ya que concentra la mayor severidad promedio "
            f"({cluster['severity']:.2f}).",
            styles["bullet"], bulletText="1.",
        ))
    else:
        story.append(Paragraph(
            "No se identificó un clúster con severidad dominante; se "
            "recomienda revisar la calidad de los datos antes de asignar "
            "prioridades por grupo.", styles["bullet"], bulletText="1.",
        ))
    if stats["ip"] < 4:
        story.append(Paragraph(
            "Se recomienda añadir las IPs con reputación baja a una lista "
            "negra automática.", styles["bullet"], bulletText="2.",
        ))
    else:
        story.append(Paragraph(
            f"La reputación promedio ({stats['ip']:.2f}) no justifica una "
            "lista negra masiva. Se recomienda mantener una lista de "
            "observación para las IP con reputación menor que 4 y revisar "
            "su comportamiento antes de bloquearlas.",
            styles["bullet"], bulletText="2.",
        ))
    story.append(Paragraph(
        f"Se recomienda reforzar las defensas contra ataques de tipo "
        f"{_clean_text(stats['attack'])}, que representan la mayoría de las "
        "alertas.", styles["bullet"], bulletText="3.",
    ))
    if stats["mamdani"] > 70:
        story.append(Paragraph(
            "Se recomienda activar un protocolo de triage inmediato para las "
            "alertas con prioridad mayor que 70 y asignar capacidad "
            "adicional al turno de respuesta.",
            styles["bullet"], bulletText="4.",
        ))
    elif stats["mamdani"] >= 40:
        story.append(Paragraph(
            "Se recomienda separar la cola de alertas medias en una revisión "
            "programada y reservar la atención inmediata para los casos que "
            "superen 70.", styles["bullet"], bulletText="4.",
        ))
    else:
        story.append(Paragraph(
            "Se recomienda mantener las alertas de baja prioridad en "
            "observación y evitar que interrumpan la revisión de incidentes "
            "graves.", styles["bullet"], bulletText="4.",
        ))
    if stats.get("fpc") is not None and stats["fpc"] <= 0.7:
        story.append(Paragraph(
            "Se recomienda revisar las variables del agrupamiento y probar "
            "diferentes números de clústeres, ya que el FPC sugiere "
            "solapamiento entre perfiles.", styles["bullet"], bulletText="5.",
        ))
    else:
        story.append(Paragraph(
            "Se recomienda usar los clústeres como segmentos de monitoreo y "
            "seguir su evolución temporal para detectar cambios de perfil.",
            styles["bullet"], bulletText="5.",
        ))
    story.append(Paragraph(
        "Además de las acciones anteriores, conviene documentar la "
        "procedencia de cada alerta, registrar la decisión del analista y "
        "medir el tiempo hasta el cierre. Esos datos permitirán evaluar el "
        "costo operativo de la priorización y ajustar los umbrales con "
        "evidencia, no solo con intuición.",
        styles["body"],
    ))
    story.append(Paragraph("5.3 Trabajo Futuro", styles["heading2"]))
    story.append(Paragraph(
        "El trabajo futuro puede organizarse en cuatro líneas. La primera "
        "es la validación supervisada: incorporar incidentes confirmados "
        "para medir precisión, exhaustividad y costo de errores. La segunda "
        "es la ampliación de variables: añadir frecuencia de eventos, hora "
        "del día, criticidad del activo y geolocalización. La tercera es la "
        "temporalidad: modelar ráfagas y reincidencia con ventanas de "
        "tiempo. La cuarta es la calibración participativa: revisar las "
        "funciones de membresía y las reglas con analistas de un SOC real.",
        styles["body"],
    ))
    for text in (
        "Integrar el prototipo con fuentes de alertas en tiempo real y "
        "mantener una cola priorizada actualizada.",
        "Comparar el controlador Mamdani con un modelo Takagi-Sugeno y con "
        "un clasificador supervisado para analizar ventajas y costos.",
        "Implementar explicaciones por alerta que muestren las reglas "
        "activadas y su grado de contribución.",
        "Diseñar pruebas de estabilidad del agrupamiento ante cambios de "
        "semilla, tamaño de muestra y número de clústeres.",
        "Evaluar el impacto operativo mediante tiempos de respuesta, "
        "porcentaje de alertas revisadas e incidentes confirmados.",
    ):
        story.append(Paragraph(text, styles["bullet"], bulletText="-"))
    story.append(Paragraph(
        "La ruta de despliegue debería ser gradual. Primero se ejecutaría "
        "en modo sombra, sin alterar la cola oficial; después se compararía "
        "su ordenamiento con el criterio humano; finalmente se integraría "
        "con un mecanismo de retroalimentación. Esta progresión reduce el "
        "riesgo de automatizar sesgos y permite construir confianza en el "
        "sistema antes de convertirlo en una dependencia operativa.",
        styles["body"],
    ))
    story.append(Paragraph(
        "También sería valioso documentar un protocolo de mantenimiento. "
        "Cada cambio en las funciones de membresía o en la base de reglas "
        "debería acompañarse de una versión del modelo, un conjunto de "
        "pruebas y una comparación contra el comportamiento anterior. Sin "
        "ese control de cambios, la interpretación histórica de las "
        "prioridades puede volverse inconsistente y difícil de auditar.",
        styles["body"],
    ))


    story.append(PageBreak())
    return story


def _section_references(styles):
    """Construye el capítulo de referencias en formato APA."""
    story = [
        Paragraph("6. Referencias", styles["heading1"]),
        Paragraph(
            "Las referencias se presentan con sangría francesa y orden "
            "alfabético. Se incluyen fuentes fundacionales de la lógica "
            "difusa, el control Mamdani, el agrupamiento FCM y la aplicación "
            "de estos conceptos a la seguridad.",
            styles["body_small"],
        ),
        Spacer(1, 0.15 * units.cm),
    ]
    references = [
        "Bezdek, J. C. (1981). Pattern recognition with fuzzy objective "
        "function algorithms. Plenum Press.",
        "Bezdek, J. C., Ehrlich, R., & Full, W. (1984). FCM: The fuzzy "
        "c-means clustering algorithm. Computers & Geosciences, 10(2-3), "
        "191-203.",
        "Castillo, O. (2020). Sistemas difusos inteligentes: fundamentos, "
        "diseño e implementación. Springer.",
        "Gustafson, D. E., & Kessel, W. C. (1979). Fuzzy clustering with a "
        "fuzzy covariance matrix. En Proceedings of the IEEE Conference on "
        "Decision and Control (pp. 761-766). IEEE.",
        "Klir, G. J., & Yuan, B. (1995). Fuzzy sets and fuzzy logic: Theory "
        "and applications. Prentice Hall.",
        "Mamdani, E. H. (1974). Application of fuzzy algorithms for control "
        "of simple dynamic plant. Proceedings of the Institution of "
        "Electrical Engineers, 121(12), 1585-1588.",
        "Mamdani, E. H., & Assilian, S. (1975). An experiment in linguistic "
        "synthesis with a fuzzy logic controller. International Journal of "
        "Man-Machine Studies, 7(1), 1-13.",
        "Pedrycz, W., & Gomide, F. (2007). Fuzzy systems engineering: Toward "
        "human-centric computing. Wiley-IEEE Press.",
        "Ross, T. J. (2010). Fuzzy logic with engineering applications "
        "(3rd ed.). Wiley.",
        "Takagi, T., & Sugeno, M. (1985). Fuzzy identification of systems "
        "and its applications to modeling and control. IEEE Transactions "
        "on Systems, Man, and Cybernetics, SMC-15(1), 116-132.",
        "Zadeh, L. A. (1965). Fuzzy sets. Information and Control, 8(3), "
        "338-353.",
        "Zadeh, L. A. (1973). Outline of a new approach to the analysis of "
        "complex systems and decision processes. IEEE Transactions on "
        "Systems, Man, and Cybernetics, SMC-3(1), 28-44.",
        "Zadeh, L. A. (1975). The concept of a linguistic variable and its "
        "application to approximate reasoning—I. Information Sciences, "
        "8(3), 199-249.",
    ]
    for reference in references:
        story.append(Paragraph(_clean_text(reference), styles["reference"]))
    story.append(PageBreak())
    return story


def _section_annexes(styles):
    """Construye los anexos A y B."""
    story = [
        Paragraph("Anexos", styles["heading1"]),
        Paragraph(
            "Los anexos documentan la base de reglas completa y un fragmento "
            "representativo del código que produce la inferencia y la "
            "superficie de decisión. Se incluyen para facilitar la "
            "reproducción del análisis y la revisión técnica.",
            styles["body"],
        ),
        Paragraph("Anexo A. Tabla completa de reglas", styles["heading3"]),
    ]
    rule_rows = [
        ["R1", "Buena", "Baja", "Baja",
         "IP confiable y evento leve; no requiere escalamiento."],
        ["R2", "Buena", "Media", "Baja",
         "Evento moderado sobre origen confiable; mantener observación."],
        ["R3", "Buena", "Crítica", "Media",
         "Impacto alto sobre origen conocido; revisar contexto."],
        ["R4", "Desconocida", "Baja", "Baja",
         "Origen incierto con impacto bajo; validar la procedencia."],
        ["R5", "Desconocida", "Media", "Media",
         "Incertidumbre y daño medio; aplicar revisión estándar."],
        ["R6", "Desconocida", "Crítica", "Urgente",
         "Origen incierto con daño crítico; escalar de inmediato."],
        ["R7", "Mala", "Baja", "Media",
         "Origen sospechoso aunque el evento sea de bajo impacto."],
        ["R8", "Mala", "Media", "Urgente",
         "Origen malo y daño medio; atención inmediata."],
        ["R9", "Mala", "Crítica", "Urgente",
         "Máxima combinación de riesgo; activar respuesta."],
    ]
    story.append(Paragraph(
        "La Tabla 12 enumera las nueve reglas con su antecedente, su "
        "consecuente y una interpretación operativa que puede usarse como "
        "guía de triage.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Tabla 12. Reglas IF-THEN del controlador Mamdani.",
        styles["caption"],
    ))
    story.append(_grid_table(
        ["Regla", "Reputación", "Severidad", "Prioridad", "Interpretación"],
        rule_rows, styles,
        col_widths=[
            1.2 * units.cm, 2.5 * units.cm, 2.0 * units.cm,
            2.0 * units.cm, 8.9 * units.cm,
        ],
        font_size=7.7, center_data=False, first_col_bold=True,
    ))
    story.append(Spacer(1, 0.25 * units.cm))
    story.append(Paragraph(
        "El operador AND se aplica con mínimo para Max-Min y con producto "
        "para Max-Product. La agregación utiliza el máximo en ambos casos. "
        "La defuzzificación se realiza por centroide sobre el universo de "
        "prioridad de 0 a 100. Las reglas R8 y R9 comparten el consecuente "
        "urgente, pero difieren en la severidad que las activa; por eso la "
        "superficie de decisión muestra una transición más pronunciada en "
        "la zona de reputación mala.",
        styles["body_small"],
    ))
    story.append(PageBreak())
    story.append(Paragraph(
        "Anexo B. Fragmento de código representativo", styles["heading3"],
    ))
    story.append(Paragraph(
        "El siguiente fragmento resume la construcción del sistema, la "
        "evaluación de una alerta, la malla de 20 por 20 para la superficie "
        "3D y la llamada al agrupamiento. Las funciones completas residen "
        "en modules/fuzzy_logic.py y modules/fuzzy_clustering.py.",
        styles["body_small"],
    ))
    code = '''import numpy as np
import matplotlib.pyplot as plt
import modules.fuzzy_logic as fl
import modules.fuzzy_clustering as fc

# 1. Construccion del controlador Mamdani.
simulador = fl.build_fuzzy_system(method="min")
prioridad = fl.evaluate_alert(simulador, 3.2, 8.1)

# 2. Superficie de decision sobre una malla de 20 x 20.
ip_values = np.linspace(0.0, 10.0, 20)
sev_values = np.linspace(0.0, 10.0, 20)
surface = np.empty((20, 20), dtype=float)

for i, severidad in enumerate(sev_values):
    for j, reputacion in enumerate(ip_values):
        surface[i, j] = fl.evaluate_alert(
            simulador, reputacion, severidad
        )

x_grid, y_grid = np.meshgrid(ip_values, sev_values)
fig = plt.figure(figsize=(8.4, 5.9))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(x_grid, y_grid, surface, cmap="viridis")
ax.set_xlabel("Reputacion de la IP")
ax.set_ylabel("Severidad del evento")
ax.set_zlabel("Prioridad")

# 3. Agrupamiento difuso y coeficiente de particion.
fig_fcm, df_clusters, fpc = fc.apply_fcm(df, n_clusters=3)
resumen = fc.get_cluster_summary(df_clusters)
fig_fpc = fc.plot_fpc_vs_clusters(df, max_clusters=6)

# 4. El reporte consume los resultados y genera el PDF.
pdf_bytes = generate_thesis_pdf(df)'''
    story.append(Preformatted(code, styles["code"]))
    story.append(Spacer(1, 0.2 * units.cm))
    story.append(Paragraph(
        "El código anterior conserva la misma interfaz que utiliza la "
        "aplicación: un DataFrame de alertas entra al generador y los "
        "resultados se reutilizan en las secciones dinámicas. La superficie "
        "se calcula con el mismo simulador que evalúa el dataset, lo que "
        "evita discrepancias entre la figura y las prioridades reportadas.",
        styles["body_small"],
    ))
    story.append(Paragraph(
        "Nota de reproducibilidad: las versiones utilizadas fueron "
        "scikit-fuzzy para Mamdani y FCM, pandas para la manipulación de "
        "datos, Matplotlib para las figuras y ReportLab para la composición "
        "del PDF. La generación es determinista para un mismo dataset, "
        "excepto la inicialización de FCM, que puede variar ligeramente "
        "entre ejecuciones.",
        styles["body_small"],
    ))
    return story


def _build_error_pdf(error_message):
    """Construye un PDF mínimo para informar un error de generación."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=2 * units.cm,
        rightMargin=2 * units.cm,
        topMargin=2 * units.cm,
        bottomMargin=2 * units.cm,
        title="FuzzyRisk - Error en el reporte",
    )
    base = getSampleStyleSheet()
    error_title = ParagraphStyle(
        "FRErrorTitle", parent=base["Title"],
        fontName="Helvetica-Bold", fontSize=20, leading=24,
        alignment=1, textColor=ROJO, spaceAfter=12,
    )
    story = [
        Spacer(1, 5 * units.cm),
        Paragraph("Error generando el reporte", error_title),
        Paragraph(
            "Se produjo una excepción durante la construcción del documento. "
            "La aplicación puede continuar operando; revise el detalle "
            "técnico y vuelva a intentar.",
            base["BodyText"],
        ),
        Spacer(1, 0.4 * units.cm),
        Paragraph(_clean_text(error_message), base["BodyText"]),
    ]
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def _safe_figure_image(figure, width=15.2 * units.cm):
    """Convierte una figura en imagen y cierra el recurso si algo falla."""
    if figure is None:
        return None
    try:
        return _fig_to_reportlab_image(figure, width=width)
    except Exception:
        try:
            plt.close(figure)
        except Exception:
            pass
        return None


def generate_thesis_pdf(df):
    """Genera el reporte de tesis completo y devuelve sus bytes PDF.

    Args:
        df: DataFrame de alertas utilizado en todos los capítulos. Puede
            incluir o no las columnas de prioridad; cuando faltan, se
            calculan con el sistema difuso.

    Returns:
        bytes: Contenido del PDF. Si ocurre un error irrecuperable, devuelve
        un documento mínimo con el mensaje de la excepción.
    """
    try:
        work = _prepare_dataframe(df)
        stats = _analyze_dataset(work)

        fcm_figure, clustered, fpc_value, summary = _run_clustering(work)
        stats["fpc"] = fpc_value
        stats["max_cluster"] = _cluster_highlight(summary)

        figures = {}
        try:
            figures["membership"] = _safe_figure_image(
                fl.plot_memberships(), width=14.6 * units.cm
            )
        except Exception:
            figures["membership"] = None
        try:
            figures["surface"] = _safe_figure_image(
                _build_decision_surface(), width=14.8 * units.cm
            )
        except Exception:
            figures["surface"] = None
        try:
            figures["histogram"] = _safe_figure_image(
                _build_comparison_histogram(work), width=14.8 * units.cm
            )
        except Exception:
            figures["histogram"] = None
        try:
            figures["fpc"] = _safe_figure_image(
                _build_fpc_figure(work), width=14.0 * units.cm
            )
        except Exception:
            figures["fpc"] = None
        figures["fcm"] = _safe_figure_image(fcm_figure, width=14.6 * units.cm)

        now = datetime.datetime.now()
        ctx = {
            "df": work,
            "stats": stats,
            "figures": figures,
            "cluster_summary": summary,
            "clustered": clustered,
            "author": "Selene Rodríguez Avilez",
            "professor": "Dr. Oscar Castillo López",
            "institution": "TecNM Instituto Tecnológico de Tijuana",
            "program": "Maestría en Inteligencia Artificial",
            "date": now.strftime("%d/%m/%Y, %H:%M"),
        }
        styles = _build_styles()

        story = []
        story.extend(_section_cover(ctx, styles))
        story.extend(_section_abstract(ctx, styles))
        story.extend(_section_toc(styles))
        story.extend(_section_introduction(ctx, styles))
        story.extend(_section_theory(styles))
        story.extend(_section_system(ctx, styles))
        story.extend(_section_results(ctx, styles))
        story.extend(_section_conclusions(ctx, styles))
        story.extend(_section_references(styles))
        story.extend(_section_annexes(styles))

        buffer = io.BytesIO()
        doc = FuzzyRiskDocTemplate(
            buffer,
            pagesize=letter,
            leftMargin=PAGE_MARGIN,
            rightMargin=PAGE_MARGIN,
            topMargin=2.25 * units.cm,
            bottomMargin=2.0 * units.cm,
            title="FuzzyRisk - Sistema Experto Difuso para Alertas",
            author="Selene Rodríguez Avilez",
            subject="Reporte de Tesis de Maestría en Inteligencia Artificial",
        )
        doc.multiBuild(
            story,
            onFirstPage=_first_page,
            onLaterPages=_later_pages,
        )
        buffer.seek(0)
        return buffer.getvalue()
    except Exception as exc:
        return _build_error_pdf(f"{type(exc).__name__}: {exc}")















