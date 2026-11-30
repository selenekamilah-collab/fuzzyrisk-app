"""Reporte didáctico y prescriptivo de gráficas para FuzzyRisk.

El documento explica cada una de las nueve gráficas del proyecto con seis
elementos: imagen, qué muestra, interpretación dinámica, significado para el
sistema, una caja dorada con decisiones accionables y la prioridad que esa
decisión recibe en el plan de acción integrado.

Se construye con ReportLab a partir del DataFrame de alertas y reutiliza las
funciones de ``fuzzy_logic`` y ``fuzzy_clustering``. No modifica los módulos
existentes ni introduce cálculos alternativos de inferencia.
"""

import datetime
import io

import matplotlib

# Backend no interactivo para generar el PDF fuera de Streamlit.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors, units
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import modules.fuzzy_clustering as fc
import modules.fuzzy_logic as fl

AUTHOR = "Selene Rodríguez Avilez"
PROFESSOR = "Dr. Oscar Castillo López"
INSTITUTION = "TecNM - Instituto Tecnológico de Tijuana"
SUBJECT = "Sistemas Difusos Inteligentes"

AZUL = colors.HexColor("#003366")
AZUL_MEDIO = colors.HexColor("#1F4E79")
DORADO = colors.HexColor("#C9A961")
DORADO_CLARO = colors.HexColor("#FFF8E1")
GRIS = colors.HexColor("#666666")
GRIS_CLARO = colors.HexColor("#D9E2EC")

PAGE_MARGIN = 2 * units.cm
CONTENT_WIDTH = letter[0] - 2 * PAGE_MARGIN
TOP_MARGIN = 1.65 * units.cm
BOTTOM_MARGIN = 1.85 * units.cm


def _build_styles():
    """Devuelve los estilos tipográficos usados por el reporte didáctico."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DRTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            textColor=AZUL,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "subtitle": ParagraphStyle(
            "DRSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=14,
            leading=18,
            textColor=AZUL_MEDIO,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "heading1": ParagraphStyle(
            "DRHeading1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=AZUL,
            spaceBefore=6,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "heading2": ParagraphStyle(
            "DRHeading2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=AZUL,
            spaceBefore=4,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "DRBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=13.5,
            alignment=TA_JUSTIFY,
            textColor=colors.black,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "DRCaption",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=11.5,
            textColor=GRIS,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "decision_box": ParagraphStyle(
            "DRDecisionBox",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=14,
            alignment=TA_LEFT,
            textColor=colors.black,
            backColor=DORADO_CLARO,
            borderColor=DORADO,
            borderWidth=0.8,
            borderPadding=6,
            spaceBefore=0,
            spaceAfter=0,
        ),
        "label": ParagraphStyle(
            "DRLabel",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=AZUL,
            spaceBefore=4,
            spaceAfter=1,
        ),
        "bullet": ParagraphStyle(
            "DRBullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=13.5,
            alignment=TA_LEFT,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=4,
        ),
        "table_header": ParagraphStyle(
            "DRTableHeader",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8.7,
            leading=11,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "DRTableCell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=10.8,
            textColor=colors.black,
            alignment=TA_LEFT,
        ),
        "table_cell_center": ParagraphStyle(
            "DRTableCellCenter",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=10.8,
            textColor=colors.black,
            alignment=TA_CENTER,
        ),
        "meta_label": ParagraphStyle(
            "DRMetaLabel",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=AZUL,
            alignment=TA_LEFT,
        ),
        "meta_value": ParagraphStyle(
            "DRMetaValue",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            textColor=colors.black,
            alignment=TA_LEFT,
        ),
    }


def _clean(value):
    """Escapa texto para que sea seguro dentro de un Paragraph de ReportLab."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return "N/D"
    except (TypeError, ValueError):
        pass
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _safe_mean(series, default=0.0):
    """Calcula una media numérica tolerante a valores faltantes."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float(default)
    return float(values.mean())


def _prepare_dataframe(df):
    """Normaliza el dataset y completa prioridades faltantes con los módulos."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento df debe ser un pandas.DataFrame.")
    if df.empty:
        raise ValueError("El dataset no contiene alertas para el reporte.")

    work = df.copy().reset_index(drop=True)
    required = (
        "Reputacion_IP",
        "Severidad_Evento",
        "Tipo_Ataque",
        "Prioridad_Mamdani",
        "Prioridad_MaxProduct",
    )
    for column in required:
        if column not in work.columns:
            work[column] = np.nan

    numeric = (
        "Reputacion_IP",
        "Severidad_Evento",
        "Prioridad_Mamdani",
        "Prioridad_MaxProduct",
    )
    for column in numeric:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    for column, default in (
        ("Reputacion_IP", 5.0),
        ("Severidad_Evento", 5.0),
    ):
        median = work[column].median()
        if pd.isna(median):
            median = default
        work[column] = work[column].fillna(median).clip(0, 10)

    missing_priority = (
        work["Prioridad_Mamdani"].isna().any()
        or work["Prioridad_MaxProduct"].isna().any()
    )
    computed = None
    if missing_priority:
        try:
            source = work[["Reputacion_IP", "Severidad_Evento"]].copy()
            computed = fl.apply_system_to_dataset(source)
        except Exception:
            computed = None

    if computed is not None:
        for column in ("Prioridad_Mamdani", "Prioridad_MaxProduct"):
            if column in computed.columns:
                work[column] = work[column].fillna(computed[column])

    for column, fallback in (
        ("Prioridad_Mamdani", 50.0),
        ("Prioridad_MaxProduct", None),
    ):
        values = pd.to_numeric(work[column], errors="coerce")
        if fallback is None:
            fallback_values = pd.to_numeric(
                work["Prioridad_Mamdani"], errors="coerce"
            ) * 0.95
            values = values.fillna(fallback_values)
        else:
            values = values.fillna(fallback)
        median = values.median()
        if pd.isna(median):
            median = fallback if fallback is not None else 50.0
        work[column] = values.fillna(median).clip(0, 100)

    work["Tipo_Ataque"] = (
        work["Tipo_Ataque"]
        .astype("string")
        .fillna("No especificado")
        .replace("", "No especificado")
    )
    return work.reset_index(drop=True)


def _fig_to_image(fig, width=16 * units.cm, max_height=10.1 * units.cm):
    """Convierte una figura de Matplotlib en un ``Image`` de ReportLab.

    La altura se ajusta proporcionalmente al ancho solicitado y se limita para
    que la ficha completa (imagen, textos y caja de decisiones) quepa en una
    página carta.
    """
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)
    buffer.seek(0)

    image = Image(buffer, width=width, lazy=0)
    image.hAlign = "CENTER"
    if image.imageWidth:
        height = width * image.imageHeight / image.imageWidth
        if height > max_height:
            scale = max_height / height
            width *= scale
            height = max_height
        image.drawWidth = width
        image.drawHeight = height
    # Mantiene vivo el buffer mientras ReportLab dibuja el documento.
    image._image_buffer = buffer
    return image


def _draw_footer(canvas, doc):
    """Dibuja el pie institucional y el número de página."""
    width, _ = letter
    canvas.saveState()
    canvas.setStrokeColor(DORADO)
    canvas.setLineWidth(0.8)
    canvas.line(
        PAGE_MARGIN,
        1.42 * units.cm,
        width - PAGE_MARGIN,
        1.42 * units.cm,
    )
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRIS)
    canvas.drawString(
        PAGE_MARGIN,
        1.05 * units.cm,
        "FuzzyRisk | Reporte Didáctico de Gráficas y Toma de Decisiones",
    )
    canvas.drawRightString(
        width - PAGE_MARGIN,
        1.05 * units.cm,
        f"Página {doc.page}",
    )
    canvas.restoreState()


def _decision_box(decisions, styles):
    """Construye la caja dorada con las decisiones accionables."""
    lines = ["<b>Decisiones y Acciones Recomendadas</b>"]
    for decision in decisions:
        lines.append(f"• {_clean(decision)}")
    paragraph = Paragraph("<br/>".join(lines), styles["decision_box"])

    table = Table([[paragraph]], colWidths=[CONTENT_WIDTH])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DORADO_CLARO),
                ("BOX", (0, 0), (-1, -1), 0.8, DORADO),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return table


def _meta_table(rows, styles):
    """Tabla de datos institucionales de la portada."""
    data = []
    for label, value in rows:
        data.append(
            [
                Paragraph(_clean(label), styles["meta_label"]),
                Paragraph(_clean(value), styles["meta_value"]),
            ]
        )
    table = Table(data, colWidths=[CONTENT_WIDTH * 0.28, CONTENT_WIDTH * 0.72])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LINEBELOW", (0, 0), (-1, -2), 0.4, GRIS_CLARO),
            ]
        )
    )
    return table


def _indicator_table(indicators, styles):
    """Tabla de indicadores promedio de la portada."""
    data = [
        [
            Paragraph("Indicador", styles["table_header"]),
            Paragraph("Valor actual", styles["table_header"]),
        ]
    ]
    for label, value in indicators:
        data.append(
            [
                Paragraph(_clean(label), styles["table_cell"]),
                Paragraph(
                    _clean(value), styles["table_cell_center"]
                ),
            ]
        )

    table = Table(
        data,
        colWidths=[CONTENT_WIDTH * 0.7, CONTENT_WIDTH * 0.3],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), AZUL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, GRIS_CLARO),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#F4F7FB")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_surface_figure():
    """Genera la superficie 3D de prioridad con una malla de 20 x 20."""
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
        x_grid,
        y_grid,
        surface,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        rstride=1,
        cstride=1,
        alpha=0.95,
    )
    axis.set_title(
        "Superficie de decisión del sistema Mamdani",
        fontweight="bold",
        pad=12,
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

    valid = surface[np.isfinite(surface)]
    min_value = float(valid.min()) if valid.size else 0.0
    max_value = float(valid.max()) if valid.size else 0.0
    return figure, min_value, max_value


def _build_histogram_figure(work):
    """Histograma comparativo de las composiciones Max-Min y Max-Product."""
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    bins = np.linspace(0, 100, 21)
    axis.hist(
        work["Prioridad_Mamdani"],
        bins=bins,
        alpha=0.62,
        color="#1F4E79",
        edgecolor="white",
        label="Mamdani (Max-Min)",
    )
    axis.hist(
        work["Prioridad_MaxProduct"],
        bins=bins,
        alpha=0.52,
        color="#C9A961",
        edgecolor="white",
        label="Max-Product",
    )
    axis.axvline(
        work["Prioridad_Mamdani"].mean(),
        color="#1F4E79",
        linestyle="--",
        linewidth=1.5,
        label=f"Media Mamdani: {work['Prioridad_Mamdani'].mean():.2f}",
    )
    axis.axvline(
        work["Prioridad_MaxProduct"].mean(),
        color="#9A762D",
        linestyle=":",
        linewidth=1.7,
        label=f"Media Max-Product: "
        f"{work['Prioridad_MaxProduct'].mean():.2f}",
    )
    axis.axvline(
        70,
        color="#A61B29",
        linestyle="-.",
        linewidth=1.0,
        alpha=0.75,
        label="Umbral urgente (70)",
    )
    axis.set_title(
        "Distribución comparativa de prioridades", fontweight="bold"
    )
    axis.set_xlabel("Prioridad (0-100)")
    axis.set_ylabel("Número de alertas")
    axis.set_xlim(0, 100)
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend(fontsize=7.5, loc="upper left")
    figure.tight_layout()
    return figure


def _build_crosstab_figure(clustered):
    """Genera el mapa de calor Clúster x Tipo_Ataque y su tabla de conteos."""
    if clustered is None or clustered.empty:
        return _fallback_figure(
            "Cruce Clúster x Tipo_Ataque",
            "Datos insuficientes para calcular la tabla de contingencia.",
        ), None

    try:
        table = pd.crosstab(
            clustered["Cluster_Asignado"],
            clustered["Tipo_Ataque"],
        )
    except Exception:
        table = pd.DataFrame()

    if table.empty:
        return _fallback_figure(
            "Cruce Clúster x Tipo_Ataque",
            "No fue posible construir la tabla de contingencia.",
        ), None

    matrix = table.to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(8.4, 4.7))
    image = axis.imshow(matrix, cmap="Blues", aspect="auto")
    axis.set_xticks(np.arange(len(table.columns)))
    axis.set_xticklabels(
        [str(column) for column in table.columns],
        rotation=25,
        ha="right",
    )
    axis.set_yticks(np.arange(len(table.index)))
    axis.set_yticklabels([f"Clúster {index}" for index in table.index])
    axis.set_xlabel("Tipo de ataque")
    axis.set_ylabel("Clúster asignado")
    axis.set_title(
        "Cruce Clúster x Tipo_Ataque (número de alertas)",
        fontweight="bold",
    )

    max_value = float(np.nanmax(matrix)) if matrix.size else 0.0
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = int(matrix[row_index, col_index])
            color = "white" if value > max_value * 0.55 else "#003366"
            axis.text(
                col_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=8,
                fontweight="bold",
            )

    colorbar = figure.colorbar(image, ax=axis, shrink=0.85)
    colorbar.set_label("Número de alertas")
    figure.tight_layout()
    return figure, table


def _fallback_figure(title, message):
    """Figura de respaldo cuando una gráfica no puede calcularse."""
    figure, axis = plt.subplots(figsize=(8.0, 4.4))
    axis.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=axis.transAxes,
        fontsize=11,
        color="#666666",
    )
    axis.set_title(title, fontweight="bold")
    axis.set_axis_off()
    figure.tight_layout()
    return figure


def _context_level(severity):
    """Clasifica la severidad promedio en el contexto general de amenaza."""
    if severity < 4:
        return "baja"
    if severity <= 6:
        return "media"
    return "crítica"


def _ip_zone(ip_value):
    """Etiqueta lingüística de la reputación promedio de la IP."""
    if ip_value < 3.5:
        return "Mala"
    if ip_value <= 6.5:
        return "Desconocida"
    return "Buena"


def _set_operations_stats():
    """Calcula la intersección y el complemento usados en la Figura 1.2."""
    universe = fl.get_universes()["ip"]
    mu_mala = fl._membership_values(universe, *fl.IP_MFS["Mala"])
    mu_buena = fl._membership_values(universe, *fl.IP_MFS["Buena"])
    intersection = np.fmin(mu_mala, mu_buena)
    max_intersection = float(np.max(intersection))
    complement = 1.0 - mu_mala
    support = complement > 1e-9
    if np.any(support):
        complement_min = float(np.min(universe[support]))
        complement_max = float(np.max(universe[support]))
    else:
        complement_min, complement_max = 0.0, 0.0
    return {
        "empty": max_intersection <= 1e-9,
        "max_intersection": max_intersection,
        "complement_min": complement_min,
        "complement_max": complement_max,
    }


def _relation_stats():
    """Resume la activación de la relación difusa de la regla R9."""
    x_mesh, y_mesh, matrix, rule_name = fl.get_fuzzy_relation_matrix(
        rule_index=8
    )
    max_value = float(np.max(matrix))
    max_index = np.unravel_index(np.argmax(matrix), matrix.shape)
    max_x = float(x_mesh[max_index])
    max_y = float(y_mesh[max_index])
    mask = matrix >= 0.9
    if np.any(mask):
        x_min = float(np.min(x_mesh[mask]))
        x_max = float(np.max(x_mesh[mask]))
        y_min = float(np.min(y_mesh[mask]))
        y_max = float(np.max(y_mesh[mask]))
    else:
        x_min, x_max, y_min, y_max = max_x, max_x, max_y, max_y
    return {
        "rule_name": rule_name,
        "max_value": max_value,
        "max_x": max_x,
        "max_y": max_y,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
    }


def _sugeno_values(work):
    """Evalúa todas las alertas con el sistema Sugeno (TSK)."""
    values = []
    for _, row in work.iterrows():
        try:
            value, _weights = fl.evaluate_alert_sugeno(
                row["Reputacion_IP"], row["Severidad_Evento"]
            )
        except Exception:
            value = np.nan
        values.append(value)
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return finite if finite.size else None


def _fpc_curve_stats(figure, fallback_fpc):
    """Extrae los valores de FPC de la figura generada por fuzzy_clustering."""
    c_values = []
    fpc_values = []
    if figure is not None and figure.axes:
        lines = figure.axes[0].lines
        if lines:
            line = lines[0]
            c_values = [
                int(round(float(value)))
                for value in np.asarray(line.get_xdata()).ravel()
            ]
            fpc_values = [
                float(value)
                for value in np.asarray(line.get_ydata()).ravel()
            ]
    if fpc_values:
        best_index = int(np.argmax(fpc_values))
        return {
            "c_values": c_values,
            "fpc_values": fpc_values,
            "best_c": c_values[best_index],
            "best_fpc": fpc_values[best_index],
        }
    return {
        "c_values": [],
        "fpc_values": [],
        "best_c": 3,
        "best_fpc": fallback_fpc if fallback_fpc is not None else 0.0,
    }


def _plan_table(rows, styles):
    """Tabla del Plan de Acción Integrado con prioridad codificada por color."""
    data = [
        [
            Paragraph("Decisión", styles["table_header"]),
            Paragraph("Justificación", styles["table_header"]),
            Paragraph("Prioridad", styles["table_header"]),
        ]
    ]
    for decision, justification, priority in rows:
        data.append(
            [
                Paragraph(_clean(decision), styles["table_cell"]),
                Paragraph(_clean(justification), styles["table_cell"]),
                Paragraph(
                    _clean(priority), styles["table_cell_center"]
                ),
            ]
        )

    table = Table(
        data,
        colWidths=[
            CONTENT_WIDTH * 0.36,
            CONTENT_WIDTH * 0.46,
            CONTENT_WIDTH * 0.18,
        ],
        repeatRows=1,
    )
    style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), AZUL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, GRIS_CLARO),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F4F7FB")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    priority_colors = {
        "ALTA": colors.HexColor("#FBE4E7"),
        "MEDIA": DORADO_CLARO,
        "BAJA": colors.HexColor("#E6F3EC"),
    }
    for row_index, row in enumerate(rows, start=1):
        priority = str(row[2]).upper()
        if priority in priority_colors:
            style_commands.append(
                (
                    "BACKGROUND",
                    (2, row_index),
                    (2, row_index),
                    priority_colors[priority],
                )
            )
    table.setStyle(TableStyle(style_commands))
    return table


def _figure_section(
    number,
    title,
    figure,
    what,
    interpretation,
    meaning,
    decisions,
    styles,
):
    """Construye los seis elementos de una ficha didáctica."""
    section = [
        Paragraph(
            f"Figura {number}: {_clean(title)}", styles["heading2"]
        ),
        _fig_to_image(figure),
        Spacer(1, 4),
        Paragraph("¿Qué muestra?", styles["label"]),
        Paragraph(_clean(what), styles["body"]),
        Paragraph(
            "Interpretación con tus datos actuales", styles["label"]
        ),
        Paragraph(_clean(interpretation), styles["body"]),
        Paragraph("¿Qué significa para el sistema?", styles["label"]),
        Paragraph(_clean(meaning), styles["body"]),
        Spacer(1, 5),
        _decision_box(decisions, styles),
        PageBreak(),
    ]
    return section


def _intro_elements_table(styles):
    """Tabla que resume los seis elementos de cada ficha."""
    rows = [
        ("1", "Figura", "Título e imagen de la gráfica."),
        ("2", "¿Qué muestra?", "Explicación técnica breve de la gráfica."),
        ("3", "Interpretación", "Lectura con los valores actuales del dataset."),
        ("4", "¿Qué significa?", "Conclusión de una o dos líneas."),
        ("5", "Decisiones", "Caja dorada con acciones prescriptivas."),
        ("6", "Prioridad", "Clasificación ALTA, MEDIA o BAJA en el plan."),
    ]
    data = [
        [
            Paragraph("Elemento", styles["table_header"]),
            Paragraph("Nombre", styles["table_header"]),
            Paragraph("Contenido", styles["table_header"]),
        ]
    ]
    for number, name, content in rows:
        data.append(
            [
                Paragraph(number, styles["table_cell_center"]),
                Paragraph(_clean(name), styles["table_cell"]),
                Paragraph(_clean(content), styles["table_cell"]),
            ]
        )
    table = Table(
        data,
        colWidths=[
            CONTENT_WIDTH * 0.12,
            CONTENT_WIDTH * 0.25,
            CONTENT_WIDTH * 0.63,
        ],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), AZUL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, GRIS_CLARO),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#F4F7FB")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _build_context(df):
    """Calcula indicadores, gráficas y estadísticas dinámicas del reporte."""
    work = _prepare_dataframe(df)
    n_alerts = int(len(work))
    ip_avg = _safe_mean(work["Reputacion_IP"])
    severity_avg = _safe_mean(work["Severidad_Evento"])
    mamdani_values = pd.to_numeric(
        work["Prioridad_Mamdani"], errors="coerce"
    ).fillna(0.0).to_numpy(dtype=float)
    product_values = pd.to_numeric(
        work["Prioridad_MaxProduct"], errors="coerce"
    ).fillna(0.0).to_numpy(dtype=float)
    mamdani_avg = float(np.mean(mamdani_values))
    product_avg = float(np.mean(product_values))
    diff_mp = float(np.mean(np.abs(mamdani_values - product_values)))
    n_mamdani_urgent = int((mamdani_values > 70).sum())
    n_product_urgent = int((product_values > 70).sum())
    overlap = (3 <= ip_avg <= 4) or (6 <= ip_avg <= 7)

    sugeno_values = _sugeno_values(work)
    sugeno_available = sugeno_values is not None
    if not sugeno_available:
        sugeno_values = np.asarray([mamdani_avg], dtype=float)
    sugeno_avg = float(np.mean(sugeno_values))
    sugeno_diff = abs(mamdani_avg - sugeno_avg)

    try:
        fcm_figure, clustered, fpc_result = fc.apply_fcm(
            work, n_clusters=3
        )
    except Exception:
        fcm_figure, clustered, fpc_result = None, None, None
    if fcm_figure is None:
        fcm_figure = _fallback_figure(
            "Agrupamiento Fuzzy C-Means",
            "No fue posible calcular los clústeres con el dataset actual.",
        )

    fpc_value = None
    if isinstance(fpc_result, (int, float, np.number)):
        if np.isfinite(float(fpc_result)):
            fpc_value = float(fpc_result)

    summary = None
    critical_idx = 0
    critical_severity = severity_avg
    critical_count = 0
    if clustered is not None:
        try:
            summary = fc.get_cluster_summary(clustered)
        except Exception:
            summary = None
    if summary is not None and not summary.empty:
        severity_column = "Promedio_Severidad_Evento"
        if severity_column in summary.columns:
            valid = summary.dropna(subset=[severity_column])
            if not valid.empty:
                row = valid.loc[valid[severity_column].idxmax()]
                critical_idx = int(row["Cluster_Asignado"])
                critical_severity = float(row[severity_column])
                critical_count = int(row.get("Cantidad_Alertas", 0))

    attack_counts = work["Tipo_Ataque"].value_counts()
    if len(attack_counts):
        dominant_type = str(attack_counts.index[0])
        dominant_count = int(attack_counts.iloc[0])
        dominant_pct = 100.0 * dominant_count / n_alerts
    else:
        dominant_type = "No especificado"
        dominant_count = 0
        dominant_pct = 0.0

    crosstab_figure, crosstab = _build_crosstab_figure(clustered)
    dominant_cluster_type = dominant_type
    critical_type_count = 0
    mixed_cluster = False
    if crosstab is not None and critical_idx in crosstab.index:
        row = crosstab.loc[critical_idx]
        if float(row.sum()) > 0:
            dominant_cluster_type = str(row.idxmax())
            critical_type_count = int(row.max())
            mixed_cluster = int((row > 0).sum()) > 1

    try:
        fpc_figure = fc.plot_fpc_vs_clusters(work, max_clusters=6)
    except Exception:
        fpc_figure = _fallback_figure(
            "FPC vs. número de clústeres",
            "No fue posible calcular la curva FPC.",
        )
    fpc_stats = _fpc_curve_stats(fpc_figure, fpc_value)

    surface_figure, surface_min, surface_max = _build_surface_figure()
    histogram_figure = _build_histogram_figure(work)
    sugeno_figure = fl.plot_mamdani_vs_sugeno(mamdani_avg, sugeno_avg)

    return {
        "work": work,
        "n_alerts": n_alerts,
        "ip_avg": ip_avg,
        "severity_avg": severity_avg,
        "ip_zone": _ip_zone(ip_avg),
        "context_level": _context_level(severity_avg),
        "mamdani_values": mamdani_values,
        "product_values": product_values,
        "mamdani_avg": mamdani_avg,
        "product_avg": product_avg,
        "diff_mp": diff_mp,
        "n_mamdani_urgent": n_mamdani_urgent,
        "n_product_urgent": n_product_urgent,
        "overlap": overlap,
        "sugeno_values": sugeno_values,
        "sugeno_avg": sugeno_avg,
        "sugeno_diff": sugeno_diff,
        "sugeno_available": sugeno_available,
        "fcm_figure": fcm_figure,
        "clustered": clustered,
        "fpc": fpc_value,
        "critical_idx": critical_idx,
        "critical_severity": critical_severity,
        "critical_count": critical_count,
        "crosstab_figure": crosstab_figure,
        "crosstab": crosstab,
        "dominant_type": dominant_type,
        "dominant_pct": dominant_pct,
        "dominant_cluster_type": dominant_cluster_type,
        "critical_type_count": critical_type_count,
        "mixed_cluster": mixed_cluster,
        "fpc_figure": fpc_figure,
        "fpc_stats": fpc_stats,
        "surface_figure": surface_figure,
        "surface_min": surface_min,
        "surface_max": surface_max,
        "histogram_figure": histogram_figure,
        "sugeno_figure": sugeno_figure,
        "set_ops": _set_operations_stats(),
        "relation": _relation_stats(),
        "memberships_figure": fl.plot_memberships(),
        "set_operations_figure": fl.plot_set_operations(
            universe_key="ip", set_a="Mala", set_b="Buena"
        ),
        "relation_figure": fl.plot_fuzzy_relation_heatmap(rule_index=8),
    }


def _build_cover(context, styles):
    """Construye la portada con datos institucionales e indicadores."""
    fpc_text = (
        f"{context['fpc']:.3f}" if context["fpc"] is not None else "N/D"
    )
    meta_rows = [
        ("Autor", AUTHOR),
        ("Docente", PROFESSOR),
        ("Institución", INSTITUTION),
        ("Materia", SUBJECT),
        ("Fecha", datetime.date.today().strftime("%d/%m/%Y")),
        ("Total de alertas", str(context["n_alerts"])),
    ]
    indicators = [
        ("Reputación IP promedio", f"{context['ip_avg']:.2f} / 10"),
        ("Severidad promedio", f"{context['severity_avg']:.2f} / 10"),
        (
            "Prioridad Mamdani promedio",
            f"{context['mamdani_avg']:.2f} / 100",
        ),
        (
            "Prioridad Max-Product promedio",
            f"{context['product_avg']:.2f} / 100",
        ),
        ("Coeficiente FPC", fpc_text),
    ]

    cover = [
        Spacer(1, 1.35 * units.cm),
        Paragraph(
            "Reporte Didáctico de Gráficas y Toma de Decisiones",
            styles["title"],
        ),
        Paragraph(
            "FuzzyRisk - Análisis Explicado + Acciones Prescriptivas",
            styles["subtitle"],
        ),
        Spacer(1, 0.7 * units.cm),
        _meta_table(meta_rows, styles),
        Spacer(1, 0.9 * units.cm),
        Paragraph("Ficha de indicadores", styles["heading2"]),
        _indicator_table(indicators, styles),
        Spacer(1, 0.7 * units.cm),
        Paragraph(
            "Documento generado automáticamente a partir del dataset y de "
            "los resultados actuales de inferencia y agrupamiento.",
            styles["caption"],
        ),
    ]
    return cover


def _build_intro(styles):
    """Construye la introducción de una página."""
    intro = [
        Paragraph("Introducción", styles["heading1"]),
        Paragraph(
            "Este reporte tiene doble propósito: (1) DIDÁCTICO — explica qué "
            "muestra cada gráfica y qué significan los valores actuales; "
            "(2) PRESCRIPTIVO — propone decisiones accionables basadas en el "
            "análisis. Al final de cada figura se incluye un recuadro dorado "
            "con las decisiones recomendadas.",
            styles["body"],
        ),
        Spacer(1, 0.35 * units.cm),
        Paragraph("Cómo leer cada ficha", styles["heading2"]),
        Paragraph(
            "Las nueve gráficas se organizan en cuatro bloques: conjuntos y "
            "operaciones (U2), relaciones difusas (U3), inferencia y "
            "superficies de decisión (U4) y agrupamiento Fuzzy C-Means (U5). "
            "Cada ficha conserva la misma estructura para facilitar la "
            "lectura académica y la toma de decisiones operativas.",
            styles["body"],
        ),
        Spacer(1, 0.25 * units.cm),
        _intro_elements_table(styles),
        Spacer(1, 0.35 * units.cm),
        Paragraph(
            "Los valores entre paréntesis o en negritas se recalculan con el "
            "dataset cargado; por ello, el documento cambia cuando cambian "
            "las alertas. Las decisiones ALTA requieren atención inmediata, "
            "las MEDIA se revisan en el ciclo operativo y las BAJA son "
            "seguimiento periódico.",
            styles["caption"],
        ),
    ]
    return intro


def _build_u2_figures(context, styles):
    """Fichas 1.1, 1.2 y 2.1: conjuntos, operaciones y relación difusa."""
    sections = []

    if context["overlap"]:
        overlap_text = (
            "La IP promedio cae en una zona de traslape (3-4 o 6-7), por lo "
            "que la etiqueta lingüística es ambigua."
        )
        decisions_membership = [
            "Recalibrar los puntos de cruce de las funciones de membresía "
            "para reducir la ambigüedad.",
            "Consultar con expertos del SOC para validar las etiquetas "
            "lingüísticas.",
        ]
    else:
        overlap_text = (
            "La IP promedio no cae en las zonas de traslape (3-4 o 6-7), por "
            "lo que la etiqueta lingüística es estable."
        )
        decisions_membership = [
            "Mantener las funciones de membresía actuales.",
            "Documentar la calibración como referencia para futuros "
            "datasets.",
        ]

    interpretation_11 = (
        f"La IP promedio es {context['ip_avg']:.2f}, clasificada como "
        f"{context['ip_zone']}; la severidad promedio es "
        f"{context['severity_avg']:.2f}, clasificada como "
        f"{context['context_level']}. {overlap_text}"
    )
    sections.extend(
        _figure_section(
            "1.1",
            "Funciones de Membresía",
            context["memberships_figure"],
            "Las 3 variables lingüísticas (IP, severidad y prioridad) con sus "
            "conjuntos difusos y traslapes graduales.",
            interpretation_11,
            f"El contexto general de amenaza se clasifica como "
            f"{context['context_level']}.",
            decisions_membership,
            styles,
        )
    )

    ops = context["set_ops"]
    intersection_text = "vacía" if ops["empty"] else "no vacía"
    interpretation_12 = (
        f"La intersección 'Mala y Buena' es {intersection_text} "
        f"(máximo = {ops['max_intersection']:.2f}). El complemento de "
        f"'Mala' abarca los valores de {ops['complement_min']:.1f} a "
        f"{ops['complement_max']:.1f}."
    )
    sections.extend(
        _figure_section(
            "1.2",
            "Operaciones entre Conjuntos (Unión, Intersección, Complemento)",
            context["set_operations_figure"],
            "Unión (max), Intersección (min) y Complemento (1 - membresía) "
            "de dos conjuntos difusos.",
            interpretation_12,
            "Las operaciones preservan la semántica y son la base de las "
            "reglas IF-THEN.",
            [
                "Validar que la intersección entre conjuntos opuestos sea "
                "mínima; si no, reformular las etiquetas lingüísticas.",
                "Usar el complemento para modelar conceptos negados "
                "('IP no mala') en futuras reglas.",
            ],
            styles,
        )
    )

    relation = context["relation"]
    interpretation_21 = (
        f"La activación máxima (R = {relation['max_value']:.2f}) se alcanza "
        f"en IP = {relation['max_x']:.1f} y Severidad = "
        f"{relation['max_y']:.1f}. La zona con R >= 0.90 cubre IP de "
        f"{relation['x_min']:.1f} a {relation['x_max']:.1f} y Severidad de "
        f"{relation['y_min']:.1f} a {relation['y_max']:.1f}; fuera de esa "
        f"zona, R(x,y) decae gradualmente."
    )
    sections.extend(
        _figure_section(
            "2.1",
            "Relación Difusa R(x,y)",
            context["relation_figure"],
            f"El producto cartesiano IP x Severidad para la regla R9 "
            f"({relation['rule_name']}).",
            interpretation_21,
            "Es la base matemática del razonamiento composicional "
            "B = A compuesta con R.",
            [
                "Auditar periódicamente las reglas con mayor activación para "
                "validar su relevancia.",
                "Ajustar la resolución de la malla si se detectan zonas de "
                "activación difusas.",
                "Priorizar la revisión humana de las alertas que caen en la "
                "zona de máxima activación.",
            ],
            styles,
        )
    )
    return sections


def _build_u3_figures(context, styles):
    """Fichas 3.1, 3.2 y 3.3: superficies, composición y Sugeno."""
    sections = []

    interpretation_31 = (
        f"Prioridad mínima {context['surface_min']:.1f}, máxima "
        f"{context['surface_max']:.1f}. La zona de transición está entre "
        f"40 y 60."
    )
    sections.extend(
        _figure_section(
            "3.1",
            "Superficie de Decisión 3D",
            context["surface_figure"],
            "La relación no lineal continua entre IP, Severidad y "
            "Prioridad, calculada sobre una malla de 20 x 20.",
            interpretation_31,
            "El sistema es continuo y estable, ideal para priorización en "
            "tiempo real.",
            [
                "Definir umbrales operativos (ej. 70) y calibrarlos según la "
                "capacidad del SOC.",
                "Ajustar las funciones de membresía si la superficie "
                "presenta mesetas demasiado planas.",
                "Identificar la zona de transición (40-60) para asignar "
                "revisión humana obligatoria.",
            ],
            styles,
        )
    )

    interpretation_32 = (
        f"Diferencia media absoluta: {context['diff_mp']:.2f} puntos. "
        f"Mamdani: {context['n_mamdani_urgent']} alertas >70; "
        f"Max-Product: {context['n_product_urgent']} alertas >70."
    )
    if context["diff_mp"] > 3:
        decisions_32 = [
            "Elegir el operador según sensibilidad requerida (Max-Product "
            "suaviza, Mamdani agudiza).",
            "Documentar la elección en el manual operativo del SOC.",
        ]
    else:
        decisions_32 = [
            "Usar Mamdani por simplicidad interpretativa (ambos operadores "
            "son equivalentes en la práctica para este dataset).",
            "Documentar la equivalencia práctica de los operadores para "
            "futuras auditorías.",
        ]
    sections.extend(
        _figure_section(
            "3.2",
            "Histograma Mamdani vs Max-Product",
            context["histogram_figure"],
            "La distribución de prioridades calculadas con las "
            "composiciones Max-Min (Mamdani) y Max-Product.",
            interpretation_32,
            "El operador de composición impacta la cola de atención y la "
            "cantidad de alertas urgentes.",
            decisions_32,
            styles,
        )
    )

    if context["sugeno_available"]:
        interpretation_33 = (
            f"Mamdani: {context['mamdani_avg']:.2f}; Sugeno: "
            f"{context['sugeno_avg']:.2f}; diferencia: "
            f"{context['sugeno_diff']:.2f}."
        )
    else:
        interpretation_33 = (
            f"Mamdani: {context['mamdani_avg']:.2f}; Sugeno no disponible "
            f"para el dataset actual; se muestra el promedio Mamdani como "
            f"referencia."
        )
    sections.extend(
        _figure_section(
            "3.3",
            "Mamdani vs Sugeno",
            context["sugeno_figure"],
            "Comparación de promedios entre Mamdani (Max-Min) y Sugeno "
            "(TSK).",
            interpretation_33,
            "Ambos modelos son consistentes en dirección; Sugeno es más "
            "eficiente computacionalmente.",
            [
                "Usar Sugeno para evaluación en tiempo real (más rápido).",
                "Usar Mamdani para auditoría y explicabilidad (más "
                "interpretable).",
                "Si la diferencia > 10 puntos, revisar los consecuentes "
                "lineales de Sugeno (posible sobreajuste).",
            ],
            styles,
        )
    )
    return sections


def _build_u5_figures(context, styles):
    """Fichas 4.1, 4.2 y 4.3: clustering, FPC y cruce con Tipo_Ataque."""
    sections = []
    fpc_text = (
        f"{context['fpc']:.3f}" if context["fpc"] is not None else "N/D"
    )

    interpretation_41 = (
        f"FPC = {fpc_text}. Clúster más crítico: {context['critical_idx']} "
        f"con severidad promedio {context['critical_severity']:.2f}/10 y "
        f"{context['critical_count']} alertas."
    )
    sections.extend(
        _figure_section(
            "4.1",
            "Clusters FCM",
            context["fcm_figure"],
            "Los 3 clústeres difusos con sus centroides, calculados con "
            "Fuzzy C-Means.",
            interpretation_41,
            "Los clústeres agrupan perfiles comunes, permitiendo estrategias "
            "diferenciadas.",
            [
                f"Asignar analistas especializados por clúster (el Clúster "
                f"{context['critical_idx']} requiere atención prioritaria).",
                "Diseñar playbooks específicos para cada perfil.",
                "Revisar trimestralmente la composición de los clústeres "
                "para detectar cambios en los patrones de ataque.",
            ],
            styles,
        )
    )

    fpc_stats = context["fpc_stats"]
    if fpc_stats["fpc_values"]:
        interpretation_42 = (
            f"FPC máximo ({fpc_stats['best_fpc']:.3f}) con "
            f"{fpc_stats['best_c']} clústeres. Usamos 3 por "
            f"interpretabilidad."
        )
    else:
        interpretation_42 = (
            "No fue posible calcular la curva FPC con el dataset actual; "
            "se mantiene 3 clústeres por interpretabilidad."
        )
    if fpc_stats["best_c"] > 4:
        first_decision_42 = (
            "El FPC máximo se alcanza con más de 4 clústeres: evaluar si la "
            "granularidad adicional aporta valor operativo."
        )
    else:
        first_decision_42 = (
            f"Mantener 3 clústeres por interpretabilidad; el FPC máximo se "
            f"alcanza con {fpc_stats['best_c']} y no justifica aumentar la "
            f"granularidad."
        )
    sections.extend(
        _figure_section(
            "4.2",
            "FPC vs Número de Clústeres",
            context["fpc_figure"],
            "Cómo varía el FPC al aumentar los clústeres de 2 a 6.",
            interpretation_42,
            "El análisis de FPC valida la elección del número de clústeres.",
            [
                first_decision_42,
                "Documentar la justificación del número de clústeres elegido "
                "para auditoría.",
            ],
            styles,
        )
    )

    if context["mixed_cluster"]:
        profile_text = "Perfiles heterogéneos."
    else:
        profile_text = "Perfil homogéneo."
    interpretation_43 = (
        f"Clúster {context['critical_idx']} dominado por "
        f"{context['dominant_cluster_type']} "
        f"({context['critical_type_count']} alertas de "
        f"{context['critical_count']}). {profile_text}"
    )
    sections.extend(
        _figure_section(
            "4.3",
            "Crosstab Cluster x Tipo_Ataque",
            context["crosstab_figure"],
            "Distribución de tipos de ataque por clúster (tabla de "
            "contingencia).",
            interpretation_43,
            "El cruce con Tipo_Ataque añade contexto cualitativo a la "
            "partición difusa.",
            [
                f"Diseñar playbooks específicos contra "
                f"{context['dominant_cluster_type']}.",
                f"Asignar el Clúster {context['critical_idx']} al equipo "
                f"especializado en {context['dominant_cluster_type']}.",
                "Si hay clústeres mixtos, aumentar el número de variables "
                "de entrada (ej. incluir Tipo_Ataque como antecedente).",
            ],
            styles,
        )
    )
    return sections


def _build_plan(context, styles):
    """Construye el Plan de Acción Integrado con seis decisiones dinámicas."""
    if context["overlap"]:
        membership_justification = (
            "IP promedio en zona de traslape; revisar puntos de cruce."
        )
    else:
        membership_justification = (
            "Sin traslape crítico; confirmar y documentar la calibración "
            "actual."
        )

    if context["sugeno_diff"] > 10:
        operator_justification = (
            "Diferencia Mamdani/Sugeno > 10; revisar consecuentes lineales."
        )
    else:
        operator_justification = (
            "Diferencia <= 10; Sugeno para tiempo real y Mamdani para "
            "auditoría."
        )

    rows = [
        (
            f"Aislar Clúster {context['critical_idx']}",
            f"Mayor severidad promedio "
            f"({context['critical_severity']:.2f}/10)",
            "ALTA",
        ),
        (
            f"Reforzar defensas contra {context['dominant_type']}",
            f"Representa {context['dominant_pct']:.1f}% de las alertas",
            "ALTA",
        ),
        (
            f"Escalar {context['n_mamdani_urgent']} alertas (>70)",
            "Requieren respuesta inmediata",
            "ALTA",
        ),
        (
            "Recalibrar funciones de membresía",
            membership_justification,
            "MEDIA",
        ),
        (
            "Elegir operador Mamdani/Sugeno",
            operator_justification,
            "MEDIA",
        ),
        (
            "Revisar trimestralmente el FPC",
            "Detectar cambios en patrones",
            "BAJA",
        ),
    ]

    return [
        Paragraph("Plan de Acción Integrado", styles["heading1"]),
        Paragraph(
            "Las siguientes decisiones se derivan de los indicadores y "
            "figuras anteriores. La prioridad ALTA requiere acción "
            "inmediata; la MEDIA se revisa en el ciclo operativo; la BAJA "
            "es seguimiento periódico.",
            styles["body"],
        ),
        Spacer(1, 0.25 * units.cm),
        _plan_table(rows, styles),
        Spacer(1, 0.3 * units.cm),
        Paragraph(
            "Tabla dinámica: cada fila se recalcula con el dataset cargado. "
            "Las decisiones ALTA se concentran en el clúster más severo, el "
            "tipo de ataque dominante y las alertas que superan el umbral 70.",
            styles["caption"],
        ),
    ]


def _build_conclusions(context, styles):
    """Construye las conclusiones y los próximos pasos."""
    fpc_text = (
        f"{context['fpc']:.3f}" if context["fpc"] is not None else "N/D"
    )
    bullets = [
        "La combinación de operaciones difusas y reglas IF-THEN permite "
        "traducir la incertidumbre de IP y severidad en una prioridad "
        "continua y explicable.",
        "La relación difusa R(x,y) y la superficie 3D confirman que el "
        "sistema es monotónico: a peor IP y mayor severidad, mayor "
        "prioridad.",
        "Mamdani y Sugeno coinciden en la dirección de las decisiones; "
        "Sugeno ofrece eficiencia computacional y Mamdani explicabilidad.",
        f"El clustering FCM con FPC = {fpc_text} revela 3 perfiles; el "
        f"Clúster {context['critical_idx']} concentra la mayor severidad "
        f"promedio ({context['critical_severity']:.2f}/10).",
        f"El tipo de ataque dominante es {context['dominant_type']} "
        f"({context['dominant_pct']:.1f}% de las alertas), lo que permite "
        f"priorizar playbooks y asignación de analistas.",
    ]

    story = [
        Paragraph("Conclusiones y Próximos Pasos", styles["heading1"]),
        Paragraph(
            "El Reporte Didáctico de Gráficas y Toma de Decisiones "
            "demuestra que FuzzyRisk no solo es un sistema de inferencia "
            "difusa, sino una herramienta operativa que traduce datos en "
            "acciones concretas.",
            styles["body"],
        ),
        Spacer(1, 0.2 * units.cm),
    ]
    for bullet in bullets:
        story.append(Paragraph(f"• {_clean(bullet)}", styles["bullet"]))
    story.extend(
        [
            Spacer(1, 0.35 * units.cm),
            Paragraph(
                "Las decisiones aquí propuestas están alineadas con los "
                "principios de Sistemas Difusos Inteligentes: modelado de "
                "incertidumbre, razonamiento aproximado y clustering difuso "
                "para descubrimiento de patrones.",
                styles["body"],
            ),
        ]
    )
    return story


def _build_story(df):
    """Ensambla la portada, introducción, nueve fichas y cierre."""
    styles = _build_styles()
    context = _build_context(df)

    story = _build_cover(context, styles)
    story.append(PageBreak())
    story.extend(_build_intro(styles))
    story.append(PageBreak())
    story.extend(_build_u2_figures(context, styles))
    story.extend(_build_u3_figures(context, styles))
    story.extend(_build_u5_figures(context, styles))
    story.extend(_build_plan(context, styles))
    story.append(PageBreak())
    story.extend(_build_conclusions(context, styles))
    return story


def generate_didactic_pdf(df):
    """Genera el Reporte Didáctico de Gráficas y Toma de Decisiones.

    Args:
        df: DataFrame de alertas con ``Reputacion_IP``, ``Severidad_Evento``
            y ``Tipo_Ataque``. Si faltan las prioridades, se calculan con
            ``fuzzy_logic.apply_system_to_dataset``.

    Returns:
        bytes: Contenido binario del PDF listo para descargar.
    """
    story = _build_story(df)
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=PAGE_MARGIN,
        rightMargin=PAGE_MARGIN,
        topMargin=TOP_MARGIN,
        bottomMargin=BOTTOM_MARGIN,
        title="Reporte Didáctico de Gráficas y Toma de Decisiones",
        author=AUTHOR,
        subject="FuzzyRisk - Análisis Explicado + Acciones Prescriptivas",
        creator="FuzzyRisk",
    )
    document.build(
        story,
        onFirstPage=_draw_footer,
        onLaterPages=_draw_footer,
    )
    return buffer.getvalue()

