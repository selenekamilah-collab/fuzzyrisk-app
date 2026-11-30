"""Generación de la presentación PowerPoint de FuzzyRisk.

La presentación resume el proyecto en 22 diapositivas y se adapta a los
indicadores del DataFrame: promedios de reputación y severidad, prioridad
Mamdani, comparación Max-Min/Max-Product, comparación con Sugeno (TSK),
tipo de ataque dominante y resultados de Fuzzy C-Means.

``generate_presentation`` devuelve los bytes del archivo PPTX. Si ocurre un
error, devuelve una presentación mínima de una diapositiva con el mensaje de
la excepción para no interrumpir la aplicación de Streamlit.
"""

import datetime
import io
import os

import matplotlib

# Backend no interactivo: permite generar las figuras sin abrir ventanas.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

import modules.fuzzy_clustering as fc
import modules.fuzzy_logic as fl


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

AZUL = RGBColor(0x00, 0x33, 0x66)
DORADO = RGBColor(0xC9, 0xA9, 0x61)
BLANCO = RGBColor(0xFF, 0xFF, 0xFF)
NEGRO = RGBColor(0x1A, 0x1A, 0x1A)
AZUL_CLARO = RGBColor(0xEA, 0xF1, 0xF8)
GRIS = RGBColor(0x60, 0x75, 0x8B)
GRIS_CLARO = RGBColor(0xD9, 0xE2, 0xEC)

SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)
TOTAL_SLIDES = 22
FONT_NAME = "Calibri"

PROJECT_AUTHOR = "Selene Rodríguez Avilez"
PROJECT_PROFESSOR = "Dr. Oscar Castillo López"
PROJECT_SUBJECT = "Sistemas Difusos Inteligentes"
PROJECT_INSTITUTION = "Tecnológico Nacional de México"
PROJECT_PROGRAM = "Maestría en Inteligencia Artificial"

MESES = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)


# ------------------------------------------------------------------ Datos
def _prepare_dataframe(df):
    """Normaliza el DataFrame y calcula columnas faltantes de prioridad."""
    if df is None:
        df = pd.DataFrame()
    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento df debe ser un pandas.DataFrame.")

    work = df.copy()
    required = (
        "ID_Alerta",
        "Reputacion_IP",
        "Severidad_Evento",
        "Tipo_Ataque",
        "Prioridad_Mamdani",
        "Prioridad_MaxProduct",
    )
    for column in required:
        if column not in work.columns:
            work[column] = pd.NA

    numeric_columns = (
        "Reputacion_IP",
        "Severidad_Evento",
        "Prioridad_Mamdani",
        "Prioridad_MaxProduct",
    )
    for column in numeric_columns:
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

    mamdani_missing = work["Prioridad_Mamdani"].isna().all()
    product_missing = work["Prioridad_MaxProduct"].isna().all()
    computed = None
    if not work.empty and (mamdani_missing or product_missing):
        try:
            source = work[["Reputacion_IP", "Severidad_Evento"]].copy()
            computed = fl.apply_system_to_dataset(source)
        except Exception:
            computed = None

    if mamdani_missing:
        if computed is not None:
            work["Prioridad_Mamdani"] = computed["Prioridad_Mamdani"].to_numpy()
        else:
            work["Prioridad_Mamdani"] = 50.0

    if product_missing:
        if computed is not None:
            work["Prioridad_MaxProduct"] = computed[
                "Prioridad_MaxProduct"
            ].to_numpy()
        else:
            work["Prioridad_MaxProduct"] = (
                pd.to_numeric(work["Prioridad_Mamdani"], errors="coerce") * 0.95
            ).round(2)

    for column in ("Prioridad_Mamdani", "Prioridad_MaxProduct"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
        median = work[column].median()
        if pd.isna(median):
            median = 50.0
        work[column] = work[column].fillna(median).clip(0, 100)

    if not work.empty:
        attacks = work["Tipo_Ataque"].astype("string").fillna("No especificado")
        attacks = attacks.str.strip().mask(
            attacks.str.strip().eq(""), "No especificado"
        )
        work["Tipo_Ataque"] = attacks

        ids = work["ID_Alerta"].astype("string")
        missing_ids = ids.isna() | ids.str.strip().eq("")
        if missing_ids.any():
            ids = ids.copy()
            ids.loc[missing_ids] = [
                f"ALERT-{index:04d}"
                for index in range(1, int(missing_ids.sum()) + 1)
            ]
        work["ID_Alerta"] = ids

    return work.reset_index(drop=True)


def _safe_mean(series, default=0.0):
    """Calcula una media numérica ignorando nulos y valores no válidos."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float(default)
    return float(values.mean())


def _priority_label(value):
    """Traduce la prioridad promedio al nivel de amenaza solicitado."""
    if value > 70:
        return "ALTO"
    if value >= 40:
        return "MODERADO"
    return "BAJO"


def _analyze_dataset(df):
    """Calcula los indicadores que alimentan los textos dinámicos."""
    count = int(len(df))
    priorities = pd.to_numeric(df["Prioridad_Mamdani"], errors="coerce")
    products = pd.to_numeric(df["Prioridad_MaxProduct"], errors="coerce")
    attacks = (
        df["Tipo_Ataque"].value_counts(dropna=False)
        if count
        else pd.Series(dtype="int64")
    )
    if len(attacks):
        dominant_attack = str(attacks.index[0])
        dominant_count = int(attacks.iloc[0])
    else:
        dominant_attack = "No especificado"
        dominant_count = 0

    difference = float((priorities - products).abs().mean()) if count else 0.0
    return {
        "count": count,
        "ip": _safe_mean(df["Reputacion_IP"]),
        "severity": _safe_mean(df["Severidad_Evento"]),
        "mamdani": _safe_mean(priorities),
        "maxproduct": _safe_mean(products),
        "difference": difference,
        "high_count": int((priorities > 70).sum()),
        "high_product_count": int((products > 70).sum()),
        "medium_count": int(((priorities >= 40) & (priorities <= 70)).sum()),
        "low_count": int((priorities < 40).sum()),
        "dominant_attack": dominant_attack,
        "dominant_count": dominant_count,
        "dominant_pct": (
            100.0 * dominant_count / count if count else 0.0
        ),
        "threat_level": _priority_label(_safe_mean(priorities)),
        "critical_severity": bool(_safe_mean(df["Severidad_Evento"]) > 7),
        "low_ip": bool(_safe_mean(df["Reputacion_IP"]) < 4),
        "fpc": None,
        "cluster": None,
    }


def _run_clustering(df):
    """Ejecuta FCM una sola vez y resume el clúster de mayor severidad."""
    figure = None
    clustered = None
    fpc_value = None
    summary = None
    try:
        figure, clustered, fpc_result = fc.apply_fcm(df, n_clusters=3)
    except Exception:
        fpc_result = None

    if isinstance(fpc_result, (int, float, np.floating)) and np.isfinite(
        float(fpc_result)
    ):
        fpc_value = float(fpc_result)

    if clustered is not None:
        try:
            summary = fc.get_cluster_summary(clustered)
        except Exception:
            summary = None

    highlight = None
    if summary is not None and not summary.empty:
        severity_column = "Promedio_Severidad_Evento"
        cluster_column = "Cluster_Asignado"
        valid = summary.dropna(subset=[severity_column])
        if (
            not valid.empty
            and severity_column in valid.columns
            and cluster_column in valid.columns
        ):
            row = valid.loc[valid[severity_column].idxmax()]
            try:
                cluster_id = int(row[cluster_column])
            except (TypeError, ValueError):
                cluster_id = str(row[cluster_column])
            highlight = {
                "id": cluster_id,
                "severity": float(row[severity_column]),
                "ip": float(row.get("Promedio_Reputacion_IP", np.nan)),
                "count": int(row.get("Cantidad_Alertas", 0)),
                "priority": float(
                    row.get("Promedio_Prioridad_Mamdani", np.nan)
                ),
            }

    return {
        "figure": figure,
        "data": clustered,
        "summary": summary,
        "fpc": fpc_value,
        "highlight": highlight,
    }


def _today_text():
    """Devuelve la fecha actual con el mes escrito en español."""
    today = datetime.date.today()
    return f"{today.day} de {MESES[today.month - 1]} de {today.year}"


# ----------------------------------------------------------------- Figuras
def _fig_to_image_stream(fig):
    """Convierte una figura de Matplotlib en un stream PNG a 150 dpi."""
    stream = io.BytesIO()
    fig.savefig(
        stream,
        format="png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    stream.seek(0)
    return stream


def _placeholder_figure(message):
    """Crea una figura sobria para avisos dentro de las diapositivas."""
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    axis.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=axis.transAxes,
        fontsize=12,
        color="#003366",
        wrap=True,
    )
    axis.set_axis_off()
    figure.tight_layout()
    return figure


def _build_decision_surface():
    """Genera la superficie Mamdani sobre una malla de 20 x 20."""
    ip_values = np.linspace(0.0, 10.0, 20)
    severity_values = np.linspace(0.0, 10.0, 20)
    surface = np.empty(
        (len(severity_values), len(ip_values)), dtype=float
    )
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
    figure = plt.figure(figsize=(8.2, 5.8))
    axis = figure.add_subplot(111, projection="3d")
    plot = axis.plot_surface(
        x_grid,
        y_grid,
        surface,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        alpha=0.95,
    )
    axis.set_title(
        "Superficie de decisión Mamdani", fontweight="bold", pad=11
    )
    axis.set_xlabel("Reputación de la IP", labelpad=7)
    axis.set_ylabel("Severidad del evento", labelpad=7)
    axis.set_zlabel("Prioridad", labelpad=7)
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 10)
    axis.set_zlim(0, 100)
    axis.view_init(elev=27, azim=-132)
    colorbar = figure.colorbar(plot, shrink=0.62, aspect=14, pad=0.09)
    colorbar.set_label("Prioridad calculada")
    figure.tight_layout()
    return figure, surface


def _build_comparison_histogram(df):
    """Construye el histograma comparativo de las dos composiciones."""
    if df.empty:
        return _placeholder_figure("Sin alertas para comparar distribuciones")

    figure, axis = plt.subplots(figsize=(7.8, 4.8))
    bins = np.linspace(0, 100, 21)
    axis.hist(
        df["Prioridad_Mamdani"],
        bins=bins,
        alpha=0.64,
        color="#003366",
        edgecolor="white",
        label="Max-Min (Mamdani)",
    )
    axis.hist(
        df["Prioridad_MaxProduct"],
        bins=bins,
        alpha=0.55,
        color="#C9A961",
        edgecolor="white",
        label="Max-Product",
    )
    mean_min = _safe_mean(df["Prioridad_Mamdani"])
    mean_product = _safe_mean(df["Prioridad_MaxProduct"])
    axis.axvline(
        mean_min,
        color="#003366",
        linestyle="--",
        linewidth=1.6,
        label=f"Media Max-Min: {mean_min:.2f}",
    )
    axis.axvline(
        mean_product,
        color="#9A762D",
        linestyle=":",
        linewidth=1.8,
        label=f"Media Max-Product: {mean_product:.2f}",
    )
    axis.set_title(
        "Distribución de prioridades por composición", fontweight="bold"
    )
    axis.set_xlabel("Prioridad (0-100)")
    axis.set_ylabel("Número de alertas")
    axis.set_xlim(0, 100)
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    return figure


# -------------------------------------------------------------- Diapositivas
def _set_background(slide, color=BLANCO):
    """Aplica un fondo sólido a la diapositiva."""
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rectangle(
    slide,
    left,
    top,
    width,
    height,
    fill_color,
    line_color=None,
    shape_type=MSO_SHAPE.RECTANGLE,
):
    """Agrega un rectángulo decorativo y devuelve la forma creada."""
    shape = slide.shapes.add_shape(
        shape_type, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(1)
    return shape


def _add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text,
    font_size=18,
    color=NEGRO,
    bold=False,
    italic=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    font_name=FONT_NAME,
):
    """Inserta un cuadro de texto con formato uniforme."""
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.02)
    frame.margin_bottom = Inches(0.02)

    lines = str(text).split("\n")
    for index, line in enumerate(lines):
        paragraph = (
            frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        )
        paragraph.alignment = align
        paragraph.space_after = Pt(2)
        run = paragraph.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return box


def _add_bullets(
    text_frame,
    items,
    font_size=18,
    color=NEGRO,
    space_after=8,
    line_spacing=1.02,
):
    """Rellena un placeholder de contenido con viñetas."""
    text_frame.clear()
    text_frame.word_wrap = True
    text_frame.vertical_anchor = MSO_ANCHOR.TOP
    text_frame.margin_left = Inches(0.05)
    text_frame.margin_right = Inches(0.05)
    text_frame.margin_top = Inches(0.02)
    text_frame.margin_bottom = Inches(0.02)

    for index, item in enumerate(items):
        if isinstance(item, tuple):
            level, text = item
        else:
            level, text = 0, item
        paragraph = (
            text_frame.paragraphs[0]
            if index == 0
            else text_frame.add_paragraph()
        )
        paragraph.text = str(text)
        paragraph.level = int(level)
        paragraph.alignment = PP_ALIGN.LEFT
        paragraph.space_after = Pt(space_after)
        paragraph.line_spacing = line_spacing
        for run in paragraph.runs:
            run.font.name = FONT_NAME
            run.font.size = Pt(font_size)
            run.font.color.rgb = color


def _add_slide_frame(slide, slide_number):
    """Dibuja la franja institucional y el pie de una diapositiva."""
    _add_rectangle(slide, 0, 0, SLIDE_WIDTH, Inches(0.11), AZUL)
    _add_rectangle(
        slide, 0, Inches(0.11), SLIDE_WIDTH, Inches(0.035), DORADO
    )
    _add_rectangle(
        slide, Inches(0.7), Inches(1.31), Inches(1.35), Inches(0.045),
        DORADO,
    )
    _add_rectangle(
        slide, Inches(0.7), Inches(7.08), Inches(11.92), Inches(0.012),
        GRIS_CLARO,
    )
    _add_textbox(
        slide,
        Inches(0.7),
        Inches(7.12),
        Inches(8.8),
        Inches(0.25),
        "FuzzyRisk · Sistema Experto Difuso para Priorización de Alertas",
        font_size=9,
        color=GRIS,
    )
    _add_textbox(
        slide,
        Inches(10.9),
        Inches(7.12),
        Inches(1.72),
        Inches(0.25),
        f"{slide_number:02d} / {TOTAL_SLIDES}",
        font_size=9,
        color=GRIS,
        align=PP_ALIGN.RIGHT,
    )


def _content_slide(prs, title, layout_index=1):
    """Crea una diapositiva de contenido con título azul de 28 pt."""
    slide = prs.slides.add_slide(prs.slide_layouts[layout_index])
    _set_background(slide)
    _add_slide_frame(slide, len(prs.slides))

    title_shape = slide.shapes.title
    if title_shape is None:
        raise ValueError("La plantilla no contiene un placeholder de título.")
    title_shape.left = Inches(0.7)
    title_shape.top = Inches(0.37)
    title_shape.width = Inches(11.9)
    title_shape.height = Inches(0.82)
    title_shape.text = title

    title_frame = title_shape.text_frame
    title_frame.word_wrap = True
    title_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    title_frame.margin_left = Inches(0.02)
    title_frame.margin_right = Inches(0.02)
    title_frame.margin_top = Inches(0.01)
    title_frame.margin_bottom = Inches(0.01)
    for paragraph in title_frame.paragraphs:
        paragraph.alignment = PP_ALIGN.LEFT
        for run in paragraph.runs:
            run.font.name = FONT_NAME
            run.font.size = Pt(28)
            run.font.bold = True
            run.font.color.rgb = AZUL
    return slide


def _body_frame(slide, left, top, width, height):
    """Reubica y limpia el placeholder de contenido."""
    body = slide.placeholders[1]
    body.left = left
    body.top = top
    body.width = width
    body.height = height
    body.text_frame.clear()
    return body.text_frame


def _add_card(
    slide,
    left,
    top,
    width,
    height,
    value,
    label,
    fill_color=AZUL,
    text_color=BLANCO,
    value_size=28,
    label_size=12,
):
    """Dibuja una tarjeta con un valor destacado y una etiqueta."""
    card = _add_rectangle(
        slide,
        left,
        top,
        width,
        height,
        fill_color,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    frame = card.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.08)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.04)

    value_paragraph = frame.paragraphs[0]
    value_paragraph.alignment = PP_ALIGN.CENTER
    value_run = value_paragraph.add_run()
    value_run.text = str(value)
    value_run.font.name = FONT_NAME
    value_run.font.size = Pt(value_size)
    value_run.font.bold = True
    value_run.font.color.rgb = text_color

    label_paragraph = frame.add_paragraph()
    label_paragraph.alignment = PP_ALIGN.CENTER
    label_run = label_paragraph.add_run()
    label_run.text = str(label)
    label_run.font.name = FONT_NAME
    label_run.font.size = Pt(label_size)
    label_run.font.color.rgb = text_color
    return card


def _add_table(
    slide,
    rows,
    left,
    top,
    width,
    height,
    font_size=15,
    column_widths=None,
):
    """Inserta una tabla institucional con encabezado azul."""
    if not rows:
        return None
    row_count = len(rows)
    column_count = max(len(row) for row in rows)
    table_shape = slide.shapes.add_table(
        row_count, column_count, left, top, width, height
    )
    table = table_shape.table

    if column_widths:
        total = sum(column_widths)
        for index, fraction in enumerate(column_widths):
            table.columns[index].width = int(width * fraction / total)

    for row_index, row in enumerate(rows):
        for column_index in range(column_count):
            value = row[column_index] if column_index < len(row) else ""
            cell = table.cell(row_index, column_index)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()

            if row_index == 0:
                cell.fill.fore_color.rgb = AZUL
                font_color = BLANCO
                bold = True
            else:
                cell.fill.fore_color.rgb = (
                    AZUL_CLARO if row_index % 2 == 0 else BLANCO
                )
                font_color = NEGRO
                bold = False

            frame = cell.text_frame
            frame.clear()
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = (
                PP_ALIGN.LEFT if column_index == 0 else PP_ALIGN.CENTER
            )
            run = paragraph.add_run()
            run.text = str(value)
            run.font.name = FONT_NAME
            run.font.size = Pt(font_size)
            run.font.bold = bold
            run.font.color.rgb = font_color

    table.first_row = True
    table.horz_banding = False
    return table


def _add_picture_fit(slide, image_stream, left, top, width, height):
    """Inserta una imagen proporcional y la centra dentro de un área."""
    picture = slide.shapes.add_picture(image_stream, left, top)
    if not picture.width or not picture.height:
        return picture
    scale = min(width / picture.width, height / picture.height)
    picture.width = int(picture.width * scale)
    picture.height = int(picture.height * scale)
    picture.left = int(left + (width - picture.width) / 2)
    picture.top = int(top + (height - picture.height) / 2)
    return picture


def _add_logo(slide, path, left, top, height, right=None):
    """Coloca un logotipo sobre una tarjeta blanca legible."""
    if not os.path.isfile(path):
        return None
    try:
        with Image.open(path) as image:
            aspect = image.width / max(image.height, 1)
    except Exception:
        aspect = 1.0
    logo_width = int(height * aspect)
    if right is not None:
        left = int(right - logo_width)
    padding = Inches(0.09)
    card = _add_rectangle(
        slide,
        int(left - padding),
        int(top - padding),
        logo_width + 2 * padding,
        height + 2 * padding,
        BLANCO,
        line_color=DORADO,
        shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    card.shadow.inherit = False
    try:
        picture = slide.shapes.add_picture(path, left, top, height=height)
    except Exception:
        return None
    return picture


# ---------------------------------------------------------------- D1 - D6
def _slide_cover(prs, stats):
    """Diapositiva 1: portada institucional."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_background(slide, AZUL)
    _add_rectangle(slide, 0, 0, SLIDE_WIDTH, Inches(0.12), DORADO)
    _add_rectangle(
        slide, Inches(0.9), Inches(1.52), Inches(11.5), Inches(0.05),
        DORADO,
    )

    left_logo = _add_logo(
        slide,
        os.path.join(ASSETS_DIR, "logo_tecnm_virtual.png"),
        Inches(0.45),
        Inches(0.32),
        Inches(1.0),
    )
    right_logo = _add_logo(
        slide,
        os.path.join(ASSETS_DIR, "logo_maestria_ia.png"),
        Inches(11.75),
        Inches(0.32),
        Inches(1.0),
        right=SLIDE_WIDTH - Inches(0.55),
    )
    if left_logo is None and right_logo is None:
        _add_textbox(
            slide,
            Inches(0.9),
            Inches(0.45),
            Inches(8.5),
            Inches(0.7),
            "TECNM · MAESTRÍA EN INTELIGENCIA ARTIFICIAL",
            font_size=12,
            color=DORADO,
            bold=True,
        )

    _add_textbox(
        slide,
        Inches(0.9),
        Inches(1.68),
        Inches(11.4),
        Inches(0.42),
        "PRESENTACIÓN DEL PROYECTO",
        font_size=13,
        color=DORADO,
        bold=True,
    )
    _add_textbox(
        slide,
        Inches(0.9),
        Inches(2.1),
        Inches(11.6),
        Inches(1.0),
        "🛡️ FuzzyRisk",
        font_size=48,
        color=BLANCO,
        bold=True,
    )
    _add_textbox(
        slide,
        Inches(0.9),
        Inches(3.12),
        Inches(11.1),
        Inches(0.95),
        "Sistema Experto Difuso para Priorización de Alertas "
        "en Ciberseguridad",
        font_size=24,
        color=BLANCO,
        bold=False,
    )
    _add_textbox(
        slide,
        Inches(0.9),
        Inches(4.16),
        Inches(8.2),
        Inches(0.45),
        "Lógica difusa · Inferencia Mamdani · Fuzzy C-Means",
        font_size=15,
        color=DORADO,
        italic=True,
    )

    info_lines = (
        f"Autor: {PROJECT_AUTHOR}\n"
        f"Docente: {PROJECT_PROFESSOR}\n"
        f"{PROJECT_INSTITUTION} · {PROJECT_PROGRAM}\n"
        f"{_today_text()}"
    )
    _add_textbox(
        slide,
        Inches(0.9),
        Inches(4.95),
        Inches(8.8),
        Inches(1.6),
        info_lines,
        font_size=14,
        color=BLANCO,
    )
    _add_card(
        slide,
        Inches(10.1),
        Inches(4.85),
        Inches(2.35),
        Inches(1.35),
        f"{stats['count']:,}",
        "alertas analizadas",
        fill_color=DORADO,
        text_color=AZUL,
        value_size=30,
        label_size=11,
    )
    _add_textbox(
        slide,
        Inches(0.9),
        Inches(6.95),
        Inches(11.5),
        Inches(0.3),
        "TecNM Virtual · Sistemas Difusos Inteligentes · 22 diapositivas",
        font_size=9,
        color=DORADO,
    )


def _slide_agenda(prs, stats):
    """Diapositiva 2: agenda de la presentación."""
    slide = _content_slide(prs, "Agenda de la presentación")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.62), Inches(7.55), Inches(4.9)
    )
    _add_bullets(
        body,
        (
            "01 · Introducción: contexto, problema y justificación",
            "02 · Marco teórico: conjuntos difusos, operaciones y membresías",
            "03 · Descripción del sistema: variables, reglas y "
            "relación difusa",
            "04 · Resultados: superficie, Mamdani/Sugeno, "
            "clustering y perfiles",
            "05 · Conclusiones, recomendaciones y trabajo futuro",
            "06 · Referencias y cierre",
        ),
        font_size=18,
        space_after=14,
    )
    _add_card(
        slide, Inches(8.75), Inches(1.7), Inches(3.75), Inches(1.2),
        f"{stats['count']:,}", "alertas en el corpus",
        value_size=27, label_size=11,
    )
    _add_card(
        slide, Inches(8.75), Inches(3.08), Inches(3.75), Inches(1.2),
        "9", "reglas difusas IF-THEN",
        value_size=27, label_size=11,
    )
    _add_card(
        slide, Inches(8.75), Inches(4.46), Inches(3.75), Inches(1.2),
        "3", "variables lingüísticas",
        value_size=27, label_size=11,
    )
    _add_textbox(
        slide, Inches(8.75), Inches(5.9), Inches(3.75), Inches(0.5),
        "Un pipeline reproducible: datos → inferencia → clústeres.",
        font_size=12, color=GRIS, italic=True, align=PP_ALIGN.CENTER,
    )


def _slide_problem(prs, stats):
    """Diapositiva 3: planteamiento del problema."""
    slide = _content_slide(prs, "El problema: fatiga de alertas")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.58), Inches(7.25), Inches(4.9)
    )
    _add_bullets(
        body,
        (
            "Fatiga de alertas: 10,000 alertas diarias, solo 50 son críticas.",
            "La lógica booleana es insuficiente para representar matices "
            "graduales de riesgo.",
            "Los umbrales rígidos generan falsos positivos, retrasos y "
            "pérdida de confianza.",
            "El analista necesita una cola de trabajo ordenada por riesgo, "
            "no por hora de llegada.",
        ),
        font_size=18,
        space_after=14,
    )
    _add_card(
        slide, Inches(8.35), Inches(1.7), Inches(4.15), Inches(1.3),
        "10,000", "alertas por día",
        value_size=30, label_size=11,
    )
    _add_card(
        slide, Inches(8.35), Inches(3.18), Inches(4.15), Inches(1.3),
        "50", "críticas reales",
        fill_color=DORADO, text_color=AZUL,
        value_size=30, label_size=11,
    )
    _add_textbox(
        slide,
        Inches(8.35),
        Inches(4.72),
        Inches(4.15),
        Inches(1.45),
        "Solo el 0.5% de las alertas exige una respuesta inmediata. "
        "El reto es encontrarlas sin ignorar el contexto.",
        font_size=14,
        color=GRIS,
        italic=True,
    )
    _add_textbox(
        slide, Inches(0.8), Inches(6.45), Inches(7.0), Inches(0.4),
        f"En este corpus se analizaron {stats['count']:,} alertas.",
        font_size=12, color=AZUL, bold=True,
    )


def _slide_justification(prs, stats):
    """Diapositiva 4: principio de incompatibilidad de Zadeh."""
    slide = _content_slide(
        prs, "Justificación: principio de incompatibilidad de Zadeh"
    )
    body = _body_frame(
        slide, Inches(0.75), Inches(1.47), Inches(11.7), Inches(1.05)
    )
    _add_bullets(
        body,
        (
            "La precisión creciente no siempre produce descripciones más "
            "útiles de un sistema complejo.",
            "La lógica difusa sustituye la frontera binaria por grados de "
            "pertenencia interpretables.",
        ),
        font_size=18,
        space_after=4,
    )
    _add_rectangle(
        slide,
        Inches(1.05),
        Inches(2.72),
        Inches(11.2),
        Inches(2.42),
        AZUL_CLARO,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    _add_textbox(
        slide,
        Inches(1.32),
        Inches(2.94),
        Inches(10.65),
        Inches(1.45),
        "«A medida que aumenta la complejidad de un sistema, disminuye "
        "nuestra capacidad para formular enunciados precisos y "
        "significativos sobre su comportamiento.»",
        font_size=22,
        color=AZUL,
        italic=True,
    )
    _add_textbox(
        slide,
        Inches(1.35),
        Inches(4.48),
        Inches(10.6),
        Inches(0.35),
        "— Lotfi A. Zadeh (1973)",
        font_size=14,
        color=GRIS,
        bold=True,
    )
    _add_textbox(
        slide,
        Inches(1.05),
        Inches(5.45),
        Inches(11.2),
        Inches(1.0),
        "En ciberseguridad, «IP buena», «severidad crítica» o «prioridad "
        "urgente» no tienen fronteras naturales. Modelarlas como conjuntos "
        "difusos conserva el contexto que un umbral binario elimina.",
        font_size=18,
        color=NEGRO,
    )
    _add_textbox(
        slide,
        Inches(1.05),
        Inches(6.43),
        Inches(11.2),
        Inches(0.35),
        f"Aplicación: {stats['count']:,} alertas priorizadas con variables "
        "lingüísticas y reglas auditables.",
        font_size=12,
        color=DORADO,
        bold=True,
    )


def _slide_objectives(prs, stats):
    """Diapositiva 5: objetivo general y objetivos específicos."""
    slide = _content_slide(prs, "Objetivos del proyecto")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.58), Inches(8.15), Inches(5.1)
    )
    _add_bullets(
        body,
        (
            "General: diseñar e implementar un sistema experto difuso para "
            "priorizar alertas de ciberseguridad.",
            "Modelar reputación de IP y severidad del evento con funciones "
            "de membresía.",
            "Construir una base de 9 reglas IF-THEN y evaluar alertas con "
            "inferencia Mamdani.",
            "Comparar la composición Max-Min con Max-Product.",
            "Descubrir perfiles de riesgo mediante Fuzzy C-Means.",
            "Automatizar la generación del reporte PDF y de esta "
            "presentación.",
        ),
        font_size=18,
        space_after=11,
    )

    _add_rectangle(
        slide,
        Inches(9.28),
        Inches(1.7),
        Inches(3.2),
        Inches(4.65),
        AZUL,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    _add_textbox(
        slide,
        Inches(9.48),
        Inches(1.92),
        Inches(2.8),
        Inches(0.4),
        "PRODUCTO FINAL",
        font_size=13,
        color=DORADO,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _add_textbox(
        slide,
        Inches(9.48),
        Inches(2.48),
        Inches(2.8),
        Inches(3.4),
        f"{stats['count']:,} alertas\n\n9 reglas\n\n2 métodos de "
        "composición\n\n3 clústeres difusos\n\n1 reporte reproducible",
        font_size=17,
        color=BLANCO,
        align=PP_ALIGN.CENTER,
    )
    _add_textbox(
        slide,
        Inches(0.8),
        Inches(6.72),
        Inches(8.0),
        Inches(0.3),
        "Enfoque académico, explicable y reproducible.",
        font_size=12,
        color=GRIS,
        italic=True,
    )


def _slide_fuzzy_sets(prs, stats):
    """Diapositiva 6: conjuntos difusos y funciones de membresía."""
    slide = _content_slide(
        prs, "Marco teórico: conjuntos difusos y membresías"
    )
    body = _body_frame(
        slide, Inches(0.75), Inches(1.55), Inches(5.18), Inches(4.45)
    )
    _add_bullets(
        body,
        (
            "Zadeh (1965) definió un conjunto difuso A sobre X mediante la "
            "función de membresía μ_A: X → [0, 1].",
            "μ_A(x) indica en qué grado x pertenece a A; los valores "
            "intermedios representan transiciones graduales.",
            "El proyecto usa funciones trapezoidales y triangulares para "
            "reputación, severidad y prioridad.",
            "La membresía conserva matices que un umbral binario "
            "descartaría.",
        ),
        font_size=18,
        space_after=10,
    )
    _add_textbox(
        slide,
        Inches(0.8),
        Inches(6.02),
        Inches(5.05),
        Inches(0.8),
        "Cada variable lingüística se describe con etiquetas como Baja, "
        "Media, Alta o Crítica.",
        font_size=11.5,
        color=GRIS,
        italic=True,
    )

    figure = fl.plot_memberships()
    image = _fig_to_image_stream(figure)
    _add_picture_fit(
        slide,
        image,
        Inches(6.05),
        Inches(1.48),
        Inches(6.7),
        Inches(5.35),
    )
    _add_textbox(
        slide,
        Inches(6.05),
        Inches(6.9),
        Inches(6.7),
        Inches(0.2),
        "Funciones de membresía utilizadas por el sistema Mamdani.",
        font_size=9,
        color=GRIS,
        align=PP_ALIGN.CENTER,
    )


def _slide_set_operations(prs, stats):
    """Diapositiva 7 (D6.5): operaciones entre conjuntos difusos."""
    slide = _content_slide(prs, "Operaciones entre Conjuntos Difusos")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.55), Inches(5.1), Inches(4.9)
    )
    _add_bullets(
        body,
        (
            "Unión (A ∪ B): max(μ_A(x), μ_B(x)); combina la pertenencia "
            "a cualquiera de los dos conjuntos.",
            "Intersección (A ∩ B): min(μ_A(x), μ_B(x)); exige pertenencia "
            "simultánea a ambos conceptos.",
            "Complemento (¬A): 1 − μ_A(x); representa el concepto "
            "lingüístico opuesto.",
        ),
        font_size=18,
        space_after=14,
    )
    _add_textbox(
        slide, Inches(0.78), Inches(6.55), Inches(5.0), Inches(0.35),
        "Las operaciones conservan la interpretación conjuntista.",
        font_size=11, color=GRIS, italic=True,
    )
    try:
        figure = fl.plot_set_operations(
            universe_key="ip", set_a="Mala", set_b="Buena"
        )
        image = _fig_to_image_stream(figure)
        _add_picture_fit(
            slide, image, Inches(6.0), Inches(1.45),
            Inches(6.75), Inches(5.15),
        )
        _add_textbox(
            slide, Inches(6.0), Inches(6.62), Inches(6.75), Inches(0.25),
            "Unión, intersección y complemento sobre la reputación de la IP.",
            font_size=9, color=GRIS, align=PP_ALIGN.CENTER,
        )
    except Exception:
        figure = _placeholder_figure(
            "No fue posible generar las operaciones difusas"
        )
        image = _fig_to_image_stream(figure)
        _add_picture_fit(
            slide, image, Inches(6.0), Inches(1.45),
            Inches(6.75), Inches(5.15),
        )


def _slide_variables(prs, stats):
    """Diapositiva 8: variables de entrada y salida."""
    slide = _content_slide(prs, "Variables del sistema difuso")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.45), Inches(11.8), Inches(0.72)
    )
    _add_bullets(
        body,
        (
            "Dos entradas y una salida describen el riesgo de cada alerta "
            "con etiquetas lingüísticas.",
        ),
        font_size=18,
        space_after=0,
    )
    rows = (
        ("Variable", "Tipo", "Universo", "Conjuntos difusos"),
        ("Reputación IP", "Entrada", "0 – 10",
         "Mala · Desconocida · Buena"),
        ("Severidad del evento", "Entrada", "0 – 10",
         "Baja · Media · Crítica"),
        ("Prioridad de la alerta", "Salida", "0 – 100",
         "Baja · Media · Urgente"),
    )
    _add_table(
        slide,
        rows,
        Inches(0.75),
        Inches(2.25),
        Inches(11.82),
        Inches(2.35),
        font_size=15,
        column_widths=(1.55, 1.0, 1.1, 2.25),
    )
    _add_textbox(
        slide,
        Inches(0.78),
        Inches(4.82),
        Inches(11.7),
        Inches(0.3),
        "Tabla 1. Variables lingüísticas y universos de discurso.",
        font_size=10,
        color=GRIS,
        italic=True,
    )
    _add_rectangle(
        slide,
        Inches(0.75),
        Inches(5.28),
        Inches(11.82),
        Inches(1.3),
        AZUL_CLARO,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    _add_textbox(
        slide,
        Inches(1.0),
        Inches(5.45),
        Inches(11.25),
        Inches(0.95),
        "La reputación usa trapmf para Mala/Buena y trimf para Desconocida. "
        "La severidad emplea Baja, Media y Crítica. La prioridad traduce la "
        "salida Mamdani a tres niveles operativos.",
        font_size=15,
        color=NEGRO,
    )
    _add_textbox(
        slide,
        Inches(0.8),
        Inches(6.72),
        Inches(11.7),
        Inches(0.25),
        f"Variables evaluadas sobre {stats['count']:,} alertas del corpus.",
        font_size=11,
        color=AZUL,
        bold=True,
    )


def _slide_rules(prs, stats):
    """Diapositiva 9: base de reglas IF-THEN."""
    slide = _content_slide(prs, "Base de reglas difusas IF-THEN")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.47), Inches(11.7), Inches(0.62)
    )
    _add_bullets(
        body,
        (
            "Nueve reglas combinan reputación y severidad para producir la "
            "prioridad de la alerta.",
        ),
        font_size=18,
        space_after=0,
    )
    rows = (
        ("Reputación IP \\ Severidad", "Baja", "Media", "Crítica"),
        ("Buena", "Baja", "Baja", "Media"),
        ("Desconocida", "Baja", "Media", "Urgente"),
        ("Mala", "Media", "Urgente", "Urgente"),
    )
    _add_table(
        slide,
        rows,
        Inches(1.3),
        Inches(2.08),
        Inches(10.65),
        Inches(2.85),
        font_size=17,
        column_widths=(2.5, 1.45, 1.45, 1.45),
    )
    _add_textbox(
        slide,
        Inches(1.35),
        Inches(5.05),
        Inches(10.55),
        Inches(0.3),
        "Tabla 2. Matriz de consecuentes de las 9 reglas Mamdani.",
        font_size=10,
        color=GRIS,
        italic=True,
    )
    _add_rectangle(
        slide,
        Inches(1.3),
        Inches(5.5),
        Inches(10.65),
        Inches(1.05),
        AZUL,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    _add_textbox(
        slide,
        Inches(1.55),
        Inches(5.68),
        Inches(10.2),
        Inches(0.65),
        "AND = min(a, b)   ·   agregación = max(...)   ·   "
        "defuzzificación = centroide",
        font_size=16,
        color=BLANCO,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _add_textbox(
        slide,
        Inches(0.8),
        Inches(6.75),
        Inches(11.7),
        Inches(0.25),
        "La misma base se reutiliza con Max-Product cambiando el operador "
        "de conjunción.",
        font_size=11,
        color=GRIS,
        italic=True,
    )


def _slide_fuzzy_relation(prs, stats):
    """Diapositiva 10 (D8.5): matriz de relación difusa R(x,y)."""
    slide = _content_slide(
        prs, "Relación Difusa: R(x,y) = min(μ_A(x), μ_B(y))"
    )
    body = _body_frame(
        slide, Inches(7.35), Inches(1.55), Inches(5.3), Inches(4.85)
    )
    _add_bullets(
        body,
        (
            "La regla R9 (IP Mala y Severidad Crítica) genera una matriz "
            "R donde cada celda mide la fuerza conjunta de los dos "
            "antecedentes.",
            "Regla de Inferencia Composicional de Zadeh: B = A ∘ R; la "
            "salida se obtiene por composición max-min entre la entrada "
            "y la relación.",
        ),
        font_size=18,
        space_after=14,
    )
    _add_textbox(
        slide, Inches(7.38), Inches(6.45), Inches(5.2), Inches(0.4),
        "La matriz es la base de la composición max-min de Zadeh.",
        font_size=11, color=GRIS, italic=True,
    )
    try:
        figure = fl.plot_fuzzy_relation_heatmap(rule_index=8)
        image = _fig_to_image_stream(figure)
        _add_picture_fit(
            slide, image, Inches(0.7), Inches(1.45),
            Inches(6.45), Inches(5.15),
        )
        _add_textbox(
            slide, Inches(0.7), Inches(6.62), Inches(6.45), Inches(0.25),
            "Matriz R de la regla R9: IP Mala + Severidad Crítica.",
            font_size=9, color=GRIS, align=PP_ALIGN.CENTER,
        )
    except Exception:
        figure = _placeholder_figure(
            "No fue posible generar la matriz de relación difusa"
        )
        image = _fig_to_image_stream(figure)
        _add_picture_fit(
            slide, image, Inches(0.7), Inches(1.45),
            Inches(6.45), Inches(5.15),
        )


def _slide_architecture(prs, stats):
    """Diapositiva 11: flujo de fuzzificación a prioridad."""
    slide = _content_slide(
        prs, "Arquitectura del sistema difuso", layout_index=5
    )
    _add_textbox(
        slide,
        Inches(0.72),
        Inches(1.42),
        Inches(11.8),
        Inches(0.45),
        "Pipeline Mamdani: de dos variables de entrada a una prioridad "
        "operativa y explicable.",
        font_size=16,
        color=GRIS,
        italic=True,
    )

    boxes = (
        ("1. Entrada", "IP + Severidad", AZUL_CLARO, AZUL),
        ("2. Fuzzificación", "μ(x) ∈ [0, 1]", AZUL, BLANCO),
        ("3. Inferencia", "9 reglas IF-THEN", AZUL, BLANCO),
        ("4. Defuzzificación", "Centroide", AZUL, BLANCO),
        ("5. Prioridad", "0 – 100", DORADO, AZUL),
    )
    start_left = Inches(0.55)
    box_width = Inches(2.18)
    box_height = Inches(1.55)
    step = Inches(2.5)
    box_top = Inches(2.28)
    for index, (title, subtitle, fill_color, text_color) in enumerate(boxes):
        box = _add_rectangle(
            slide,
            start_left + index * step,
            box_top,
            box_width,
            box_height,
            fill_color,
            AZUL,
            MSO_SHAPE.ROUNDED_RECTANGLE,
        )
        frame = box.text_frame
        frame.clear()
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame.margin_left = Inches(0.06)
        frame.margin_right = Inches(0.06)
        first = frame.paragraphs[0]
        first.alignment = PP_ALIGN.CENTER
        first_run = first.add_run()
        first_run.text = title
        first_run.font.name = FONT_NAME
        first_run.font.size = Pt(15)
        first_run.font.bold = True
        first_run.font.color.rgb = text_color
        second = frame.add_paragraph()
        second.alignment = PP_ALIGN.CENTER
        second_run = second.add_run()
        second_run.text = subtitle
        second_run.font.name = FONT_NAME
        second_run.font.size = Pt(11.5)
        second_run.font.color.rgb = text_color

    for index in range(4):
        _add_rectangle(
            slide,
            start_left + index * step + box_width + Inches(0.07),
            Inches(2.9),
            Inches(0.18),
            Inches(0.32),
            DORADO,
            None,
            MSO_SHAPE.RIGHT_ARROW,
        )

    details = (
        ("Entrada", "Reputación IP\nSeveridad del evento"),
        ("Motor", f"{stats['count']:,} alertas\n9 reglas Mamdani"),
        ("Salida", "Prioridad continua\nNivel lingüístico"),
    )
    for index, (label, value) in enumerate(details):
        left = Inches(0.75 + index * 4.05)
        _add_rectangle(
            slide,
            left,
            Inches(4.55),
            Inches(3.7),
            Inches(1.3),
            BLANCO,
            GRIS_CLARO,
            MSO_SHAPE.ROUNDED_RECTANGLE,
        )
        _add_textbox(
            slide,
            left + Inches(0.2),
            Inches(4.72),
            Inches(3.3),
            Inches(0.3),
            label.upper(),
            font_size=11,
            color=DORADO,
            bold=True,
        )
        _add_textbox(
            slide,
            left + Inches(0.2),
            Inches(5.02),
            Inches(3.3),
            Inches(0.7),
            value,
            font_size=15,
            color=AZUL,
            bold=True,
        )
    _add_textbox(
        slide,
        Inches(0.75),
        Inches(6.25),
        Inches(11.75),
        Inches(0.6),
        "La transparencia del pipeline permite auditar cada decisión: "
        "membresías → reglas activadas → valor defuzzificado.",
        font_size=15,
        color=NEGRO,
        align=PP_ALIGN.CENTER,
    )


def _slide_surface(prs, stats):
    """Diapositiva 12: superficie 3D de decisión."""
    slide = _content_slide(prs, "Resultados: superficie de decisión 3D")
    figure, surface = _build_decision_surface()
    valid = surface[np.isfinite(surface)]
    minimum = float(valid.min()) if valid.size else 0.0
    maximum = float(valid.max()) if valid.size else 0.0

    body = _body_frame(
        slide, Inches(0.72), Inches(1.55), Inches(3.95), Inches(5.0)
    )
    _add_bullets(
        body,
        (
            "Malla de 20 × 20 evaluada con fl.evaluate_alert.",
            f"Prioridad mínima simulada: {minimum:.1f}; máxima: "
            f"{maximum:.1f}.",
            "La prioridad crece al deteriorarse la reputación y aumentar la "
            "severidad.",
            "La transición suave evita saltos artificiales entre categorías.",
        ),
        font_size=18,
        space_after=12,
    )
    image = _fig_to_image_stream(figure)
    _add_picture_fit(
        slide,
        image,
        Inches(4.72),
        Inches(1.47),
        Inches(7.95),
        Inches(5.35),
    )
    _add_textbox(
        slide,
        Inches(4.72),
        Inches(6.88),
        Inches(7.95),
        Inches(0.25),
        "Superficie generada dinámicamente por el sistema Mamdani.",
        font_size=9,
        color=GRIS,
        align=PP_ALIGN.CENTER,
    )


def _slide_comparison(prs, df, stats):
    """Diapositiva 13: comparación Max-Min vs Max-Product."""
    slide = _content_slide(
        prs, "Resultados: Max-Min vs. Max-Product"
    )
    body = _body_frame(
        slide, Inches(0.75), Inches(1.45), Inches(5.5), Inches(0.7)
    )
    _add_bullets(
        body,
        (
            "Promedios y distribución de prioridades para las dos formas "
            "de composición.",
        ),
        font_size=18,
        space_after=0,
    )
    product_high = stats.get("high_product_count", 0)
    rows = (
        ("Método", "Media", "Alertas > 70"),
        ("Max-Min", f"{stats['mamdani']:.2f}", f"{stats['high_count']}"),
        ("Max-Product", f"{stats['maxproduct']:.2f}", f"{product_high}"),
    )
    _add_table(
        slide,
        rows,
        Inches(0.75),
        Inches(2.18),
        Inches(5.55),
        Inches(1.85),
        font_size=15,
        column_widths=(1.35, 1.0, 1.25),
    )
    _add_textbox(
        slide,
        Inches(0.78),
        Inches(4.18),
        Inches(5.5),
        Inches(0.25),
        "Tabla 3. Comparación de las composiciones difusas.",
        font_size=9,
        color=GRIS,
        italic=True,
    )
    _add_card(
        slide,
        Inches(0.75),
        Inches(4.65),
        Inches(2.55),
        Inches(1.05),
        f"{stats['difference']:.2f}",
        "diferencia media absoluta",
        fill_color=AZUL,
        value_size=25,
        label_size=10,
    )
    _add_card(
        slide,
        Inches(3.55),
        Inches(4.65),
        Inches(2.75),
        Inches(1.05),
        f"{stats['high_count']}",
        "alertas sobre el umbral 70",
        fill_color=DORADO,
        text_color=AZUL,
        value_size=25,
        label_size=10,
    )
    _add_textbox(
        slide,
        Inches(0.75),
        Inches(5.92),
        Inches(5.55),
        Inches(0.78),
        "Max-Product suaviza la conjunción. La diferencia observada "
        "cuantifica cuánto cambia la cola de atención según el operador.",
        font_size=14,
        color=NEGRO,
    )

    figure = _build_comparison_histogram(df)
    image = _fig_to_image_stream(figure)
    _add_picture_fit(
        slide,
        image,
        Inches(6.55),
        Inches(1.52),
        Inches(6.15),
        Inches(5.12),
    )
    _add_textbox(
        slide,
        Inches(6.55),
        Inches(6.82),
        Inches(6.15),
        Inches(0.25),
        "Histograma comparativo de prioridades (0-100).",
        font_size=9,
        color=GRIS,
        align=PP_ALIGN.CENTER,
    )


def _slide_sugeno_comparison(prs, df, stats):
    """Diapositiva 14 (D11.5): comparación Mamdani vs Sugeno (TSK)."""
    slide = _content_slide(prs, "Comparación: Mamdani vs Sugeno (TSK)")
    records = []
    mamdani_values = []
    sugeno_values = []
    try:
        simulator = fl.build_fuzzy_system()
        for _, alert in df.iterrows():
            try:
                ip_value = float(alert["Reputacion_IP"])
                severity_value = float(alert["Severidad_Evento"])
                mamdani_value = fl.evaluate_alert(
                    simulator, ip_value, severity_value
                )
                sugeno_value, _ = fl.evaluate_alert_sugeno(
                    ip_value, severity_value
                )
            except Exception:
                continue
            records.append({
                "id": str(alert["ID_Alerta"]),
                "ip": ip_value,
                "severity": severity_value,
                "mamdani": mamdani_value,
                "sugeno": sugeno_value,
            })
            mamdani_values.append(mamdani_value)
            sugeno_values.append(sugeno_value)
    except Exception:
        records = []
        mamdani_values = []
        sugeno_values = []

    rows = [("ID", "IP", "Severidad", "Mamdani", "Sugeno")]
    for record in records[:5]:
        rows.append((
            record["id"],
            f"{record['ip']:.2f}",
            f"{record['severity']:.2f}",
            f"{record['mamdani']:.2f}",
            f"{record['sugeno']:.2f}",
        ))
    if len(rows) == 1:
        rows.append(("Sin datos", "-", "-", "-", "-"))
    _add_table(
        slide, rows, Inches(0.72), Inches(1.72),
        Inches(6.45), Inches(3.0), font_size=12,
        column_widths=(1.85, 0.85, 1.0, 1.2, 1.1),
    )
    _add_textbox(
        slide, Inches(0.75), Inches(4.82), Inches(6.4), Inches(0.25),
        "Tabla 4. Comparación de motores en cinco alertas.",
        font_size=9, color=GRIS, italic=True,
    )
    _add_textbox(
        slide, Inches(0.75), Inches(5.2), Inches(6.4), Inches(1.4),
        "El modelo Sugeno puede superar 100 en casos extremos por sus "
        "consecuentes lineales; es una prioridad relativa, no un "
        "porcentaje.",
        font_size=13, color=NEGRO,
    )
    try:
        if not mamdani_values or not sugeno_values:
            raise ValueError("Sin datos para comparar")
        figure = fl.plot_mamdani_vs_sugeno(mamdani_values, sugeno_values)
        image = _fig_to_image_stream(figure)
        _add_picture_fit(
            slide, image, Inches(7.35), Inches(1.5),
            Inches(5.45), Inches(4.95),
        )
        _add_textbox(
            slide, Inches(7.35), Inches(6.58), Inches(5.45), Inches(0.25),
            "Promedios del dataset para ambos motores de inferencia.",
            font_size=9, color=GRIS, align=PP_ALIGN.CENTER,
        )
    except Exception:
        figure = _placeholder_figure(
            "No fue posible comparar Mamdani y Sugeno"
        )
        image = _fig_to_image_stream(figure)
        _add_picture_fit(
            slide, image, Inches(7.35), Inches(1.5),
            Inches(5.45), Inches(4.95),
        )


def _slide_clustering(prs, stats):
    """Diapositiva 15: agrupamiento Fuzzy C-Means y FPC."""
    slide = _content_slide(
        prs, "Resultados: agrupamiento Fuzzy C-Means"
    )
    cluster = stats.get("cluster") or {}
    fpc_value = cluster.get("fpc")
    highlight = cluster.get("highlight")

    if fpc_value is None:
        fpc_text = (
            "El FPC no pudo estimarse por limitaciones del tamaño muestral."
        )
    elif fpc_value > 0.7:
        fpc_text = (
            f"FPC = {fpc_value:.3f}: la partición es relativamente nítida "
            "y los clústeres están bien separados."
        )
    else:
        fpc_text = (
            f"FPC = {fpc_value:.3f}: existe solapamiento moderado entre "
            "clústeres, esperable en datos de riesgo continuos."
        )

    if highlight:
        cluster_text = (
            f"Clúster {highlight['id']}: mayor severidad promedio "
            f"({highlight['severity']:.2f}/10) con "
            f"{highlight['count']} alertas."
        )
    else:
        cluster_text = (
            "No fue posible identificar un clúster dominante con los datos "
            "disponibles."
        )

    body = _body_frame(
        slide, Inches(0.75), Inches(1.55), Inches(5.25), Inches(3.75)
    )
    _add_bullets(
        body,
        (
            "Fuzzy C-Means con c = 3 permite pertenencias parciales y no "
            "impone fronteras rígidas.",
            fpc_text,
            cluster_text,
            "Los centroides resumen perfiles de reputación y severidad para "
            "orientar la revisión.",
        ),
        font_size=18,
        space_after=9,
    )

    if fpc_value is None:
        fpc_display = "N/D"
    else:
        fpc_display = f"{fpc_value:.3f}"
    _add_card(
        slide,
        Inches(0.75),
        Inches(5.48),
        Inches(5.25),
        Inches(0.95),
        fpc_display,
        "Coeficiente de Partición Difusa (FPC)",
        fill_color=AZUL,
        value_size=25,
        label_size=10,
    )

    figure = cluster.get("figure")
    if figure is None:
        figure = _placeholder_figure(
            "Datos insuficientes para ejecutar Fuzzy C-Means"
        )
    image = _fig_to_image_stream(figure)
    _add_picture_fit(
        slide,
        image,
        Inches(6.35),
        Inches(1.48),
        Inches(6.35),
        Inches(5.2),
    )
    _add_textbox(
        slide,
        Inches(6.35),
        Inches(6.82),
        Inches(6.35),
        Inches(0.25),
        "Clústeres difusos y centroides sobre reputación y severidad.",
        font_size=9,
        color=GRIS,
        align=PP_ALIGN.CENTER,
    )


def _slide_attack_profiles(prs, stats):
    """Diapositiva 16 (D12.5): perfiles de riesgo por tipo de ataque."""
    slide = _content_slide(prs, "Perfiles de Riesgo por Tipo de Ataque")
    cluster = stats.get("cluster") or {}
    clustered = cluster.get("data")
    dominant = {}
    try:
        if (
            clustered is None
            or clustered.empty
            or "Cluster_Asignado" not in clustered.columns
            or "Tipo_Ataque" not in clustered.columns
        ):
            raise ValueError("Sin datos de clúster")
        contingency = pd.crosstab(
            clustered["Cluster_Asignado"], clustered["Tipo_Ataque"]
        )
        for cluster_id in contingency.index:
            row = contingency.loc[cluster_id]
            if float(row.sum()) > 0:
                key = (
                    int(cluster_id)
                    if str(cluster_id).strip().isdigit()
                    else cluster_id
                )
                dominant[key] = str(row.idxmax())
        display = contingency.copy()
        totals = display.sum(axis=0).sort_values(ascending=False)
        top = list(totals.index[:5])
        remaining = [column for column in display.columns
                     if column not in top]
        if remaining:
            display["Otros"] = display[remaining].sum(axis=1)
            display = display[top + ["Otros"]]
        else:
            display = display[top]
        headers = ["Clúster"] + [str(column) for column in display.columns]
        rows = [tuple(headers)]
        for cluster_id, row in display.iterrows():
            rows.append(
                (str(cluster_id),)
                + tuple(str(int(value)) for value in row.values)
            )
        _add_table(
            slide, rows, Inches(0.7), Inches(1.75),
            Inches(7.7), Inches(2.6), font_size=10,
        )
        _add_textbox(
            slide, Inches(0.73), Inches(4.42), Inches(7.6), Inches(0.25),
            "Tabla 5. Contingencia clúster × tipo de ataque (top 5).",
            font_size=9, color=GRIS, italic=True,
        )
    except Exception:
        rows = (
            ("Clúster", "Tipo de ataque"),
            ("Sin datos", "No fue posible calcular la contingencia"),
        )
        _add_table(
            slide, rows, Inches(0.7), Inches(1.75),
            Inches(7.7), Inches(1.4), font_size=12,
            column_widths=(1.0, 3.0),
        )
    cluster_0 = dominant.get(0, "sin un tipo dominante identificado")
    cluster_1 = dominant.get(1, "sin un tipo dominante identificado")
    body = _body_frame(
        slide, Inches(8.65), Inches(1.7), Inches(4.0), Inches(4.8)
    )
    _add_bullets(
        body,
        (
            f"El Clúster 0 concentra {cluster_0}.",
            f"El Clúster 1 concentra {cluster_1}.",
        ),
        font_size=18,
        space_after=16,
    )
    _add_textbox(
        slide, Inches(0.75), Inches(5.0), Inches(7.6), Inches(1.4),
        "El cruce permite diseñar estrategias de defensa diferenciadas "
        "según el tipo de amenaza que caracteriza cada perfil.",
        font_size=14, color=NEGRO,
    )
    _add_textbox(
        slide, Inches(8.68), Inches(6.35), Inches(3.95), Inches(0.5),
        "Perfiles calculados con Fuzzy C-Means (c = 3).",
        font_size=11, color=GRIS, italic=True,
    )


def _slide_dynamic_analysis(prs, stats):
    """Diapositiva 17: lectura dinámica de los indicadores."""
    slide = _content_slide(prs, "Análisis dinámico de los resultados")
    if stats["critical_severity"]:
        severity_reading = (
            f"La severidad promedio es {stats['severity']:.2f}/10: se "
            "considera severidad crítica y exige revisión inmediata."
        )
        severity_label = "CRÍTICA"
    else:
        severity_reading = (
            f"La severidad promedio es {stats['severity']:.2f}/10: no "
            "supera el umbral crítico de 7, pero requiere seguimiento."
        )
        severity_label = "NO CRÍTICA"

    if stats["low_ip"]:
        ip_reading = (
            f"La reputación media ({stats['ip']:.2f}/10) es baja; "
            "predominan IPs con historial desfavorable."
        )
    else:
        ip_reading = (
            f"La reputación media ({stats['ip']:.2f}/10) es intermedia; "
            "el contexto de red debe combinarse con la severidad."
        )

    body = _body_frame(
        slide, Inches(0.75), Inches(1.55), Inches(7.45), Inches(5.12)
    )
    _add_bullets(
        body,
        (
            f"Nivel de amenaza {stats['threat_level']}: la prioridad "
            f"Mamdani promedio es {stats['mamdani']:.2f}/100.",
            severity_reading,
            f"Tipo de ataque dominante: {stats['dominant_attack']}, con "
            f"{stats['dominant_count']} alertas "
            f"({stats['dominant_pct']:.1f}% del corpus).",
            ip_reading,
            f"Distribución: {stats['high_count']} alertas altas, "
            f"{stats['medium_count']} medias y {stats['low_count']} bajas.",
        ),
        font_size=18,
        space_after=12,
    )
    _add_card(
        slide, Inches(8.5), Inches(1.68), Inches(4.05), Inches(1.12),
        f"{stats['mamdani']:.2f}", "prioridad Mamdani promedio",
        value_size=26, label_size=10,
    )
    _add_card(
        slide, Inches(8.5), Inches(2.98), Inches(4.05), Inches(1.12),
        f"{stats['severity']:.2f}", f"severidad promedio · {severity_label}",
        fill_color=DORADO, text_color=AZUL,
        value_size=26, label_size=10,
    )
    _add_card(
        slide, Inches(8.5), Inches(4.28), Inches(4.05), Inches(1.12),
        stats["dominant_attack"], "tipo de ataque dominante",
        value_size=18, label_size=10,
    )
    _add_textbox(
        slide,
        Inches(8.5),
        Inches(5.62),
        Inches(4.05),
        Inches(0.85),
        f"Nivel general: {stats['threat_level']}. La lectura combina "
        "prioridad, severidad y frecuencia.",
        font_size=12,
        color=GRIS,
        italic=True,
        align=PP_ALIGN.CENTER,
    )


def _slide_recommendations(prs, stats):
    """Diapositiva 18: recomendaciones derivadas de los datos."""
    slide = _content_slide(prs, "Recomendaciones operativas")
    cluster = stats.get("cluster") or {}
    highlight = cluster.get("highlight")
    if highlight:
        cluster_action = (
            f"Bloquear IPs del clúster {highlight['id']} (mayor severidad "
            f"promedio: {highlight['severity']:.2f}/10)."
        )
    else:
        cluster_action = (
            "Revisar manualmente las IPs con peor reputación antes de "
            "aplicar bloqueos masivos."
        )

    attack_action = (
        f"Reforzar defensas contra {stats['dominant_attack']}: concentra "
        f"{stats['dominant_count']} alertas "
        f"({stats['dominant_pct']:.1f}%)."
    )
    if stats["critical_severity"]:
        protocol_action = (
            "Activar el protocolo de severidad crítica y asignar revisión "
            "inmediata a las alertas urgentes."
        )
    else:
        protocol_action = (
            "Mantener monitoreo continuo y revisar semanalmente la "
            "severidad promedio."
        )
    if stats["threat_level"] == "ALTO":
        queue_action = (
            "Priorizar primero las alertas con prioridad > 70 y automatizar "
            "su escalamiento."
        )
    else:
        queue_action = (
            "Usar la prioridad difusa para ordenar la cola diaria y evitar "
            "que los umbrales rígidos oculten casos medios."
        )

    body = _body_frame(
        slide, Inches(0.75), Inches(1.55), Inches(7.55), Inches(5.12)
    )
    _add_bullets(
        body,
        (
            cluster_action,
            attack_action,
            protocol_action,
            queue_action,
            "Documentar cada bloqueo y recalibrar las funciones de "
            "membresía con retroalimentación del SOC.",
        ),
        font_size=18,
        space_after=13,
    )

    _add_rectangle(
        slide,
        Inches(8.62),
        Inches(1.65),
        Inches(3.95),
        Inches(4.85),
        AZUL,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    _add_textbox(
        slide,
        Inches(8.86),
        Inches(1.88),
        Inches(3.48),
        Inches(0.4),
        "PLAYBOOK SUGERIDO",
        font_size=13,
        color=DORADO,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _add_textbox(
        slide,
        Inches(8.86),
        Inches(2.45),
        Inches(3.48),
        Inches(3.7),
        "1. Aislar clúster crítico\n\n"
        "2. Bloquear/limitar IPs de mala reputación\n\n"
        "3. Reforzar el vector dominante\n\n"
        "4. Escalar prioridad > 70\n\n"
        "5. Revisar y recalibrar",
        font_size=14,
        color=BLANCO,
    )
    _add_textbox(
        slide,
        Inches(0.78),
        Inches(6.75),
        Inches(7.5),
        Inches(0.25),
        f"Recomendaciones calculadas para {stats['count']:,} alertas.",
        font_size=11,
        color=GRIS,
        italic=True,
    )


def _slide_conclusions(prs, stats):
    """Diapositiva 19: conclusiones del proyecto."""
    slide = _content_slide(prs, "Conclusiones")
    cluster = stats.get("cluster") or {}
    fpc_value = cluster.get("fpc")
    fpc_text = f"{fpc_value:.3f}" if fpc_value is not None else "N/D"

    body = _body_frame(
        slide, Inches(0.75), Inches(1.58), Inches(8.15), Inches(5.0)
    )
    _add_bullets(
        body,
        (
            "Se implementó un sistema Mamdani completo que convierte "
            "reputación y severidad en una prioridad operativa.",
            "Las 9 reglas IF-THEN ofrecen decisiones auditables y "
            "consistentes con el conocimiento del analista.",
            f"El sistema evaluó {stats['count']:,} alertas; "
            f"{stats['high_count']} quedaron por encima de 70. Fuzzy "
            "C-Means y el FPC añadieron perfiles de riesgo.",
            "El reporte PDF y la presentación automatizan la comunicación "
            "de resultados para la tesis.",
        ),
        font_size=18,
        space_after=14,
    )

    _add_card(
        slide, Inches(9.2), Inches(1.7), Inches(3.35), Inches(1.08),
        f"{stats['count']:,}", "alertas evaluadas",
        value_size=25, label_size=10,
    )
    _add_card(
        slide, Inches(9.2), Inches(2.98), Inches(3.35), Inches(1.08),
        f"{stats['high_count']}", "prioridad > 70",
        fill_color=DORADO, text_color=AZUL,
        value_size=25, label_size=10,
    )
    _add_card(
        slide, Inches(9.2), Inches(4.26), Inches(3.35), Inches(1.08),
        fpc_text, "Coeficiente FPC",
        value_size=25, label_size=10,
    )
    _add_textbox(
        slide,
        Inches(0.8),
        Inches(6.55),
        Inches(11.8),
        Inches(0.4),
        "Conclusión central: la lógica difusa reduce la brecha entre "
        "volumen de alertas y capacidad de respuesta humana.",
        font_size=14,
        color=AZUL,
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def _slide_future_work(prs, stats):
    """Diapositiva 20: limitaciones y líneas de trabajo futuro."""
    slide = _content_slide(prs, "Limitaciones y trabajo futuro")
    body = _body_frame(
        slide, Inches(0.75), Inches(1.6), Inches(5.45), Inches(4.85)
    )
    _add_bullets(
        body,
        (
            "El corpus es acotado y de naturaleza demostrativa.",
            "Las funciones de membresía requieren calibración con "
            "expertos del SOC.",
            "El número de clústeres se fijó en tres para facilitar la "
            "interpretación.",
            "No se modela todavía la evolución temporal de las campañas.",
        ),
        font_size=18,
        space_after=14,
    )
    _add_textbox(
        slide,
        Inches(0.78),
        Inches(6.48),
        Inches(5.4),
        Inches(0.3),
        "Limitaciones del prototipo actual",
        font_size=12,
        color=GRIS,
        italic=True,
        align=PP_ALIGN.CENTER,
    )

    _add_rectangle(
        slide,
        Inches(6.55),
        Inches(1.6),
        Inches(6.0),
        Inches(5.2),
        AZUL,
        DORADO,
        MSO_SHAPE.ROUNDED_RECTANGLE,
    )
    _add_textbox(
        slide,
        Inches(6.82),
        Inches(1.84),
        Inches(5.45),
        Inches(0.4),
        "LÍNEAS FUTURAS",
        font_size=14,
        color=DORADO,
        bold=True,
    )
    future_lines = (
        "• Validar con alertas reales anonimizadas de un SOC.\n\n"
        "• Ajustar membresías con aprendizaje evolutivo o ANFIS.\n\n"
        "• Incorporar variables temporales: frecuencia, ventana horaria "
        "y persistencia.\n\n"
        "• Optimizar el número de clústeres con índices de validación.\n\n"
        "• Desplegar la priorización como API y tablero en tiempo real.\n\n"
        "• Integrar explicabilidad por regla activada para cada alerta."
    )
    _add_textbox(
        slide,
        Inches(6.82),
        Inches(2.35),
        Inches(5.45),
        Inches(4.2),
        future_lines,
        font_size=14,
        color=BLANCO,
    )


def _slide_references(prs, stats):
    """Diapositiva 21: referencias clave en formato abreviado."""
    slide = _content_slide(prs, "Referencias clave")
    references = (
        "Zadeh, L. A. (1965). Fuzzy sets. Information and Control, 8(3), "
        "338–353.",
        "Zadeh, L. A. (1973). Outline of a new approach to the analysis of "
        "complex systems and decision processes. IEEE Transactions on "
        "Systems, Man, and Cybernetics, SMC-3(1), 28–44.",
        "Mamdani, E. H., & Assilian, S. (1975). An experiment in linguistic "
        "synthesis with a fuzzy logic controller. International Journal of "
        "Man-Machine Studies, 7(1), 1–13.",
        "Bezdek, J. C. (1981). Pattern Recognition with Fuzzy Objective "
        "Function Algorithms. Plenum Press.",
        "Ross, T. J. (2010). Fuzzy Logic with Engineering Applications "
        "(3rd ed.). Wiley.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in "
        "Python. Journal of Machine Learning Research, 12, 2825–2830.",
    )
    body = _body_frame(
        slide, Inches(0.75), Inches(1.55), Inches(11.75), Inches(5.18)
    )
    _add_bullets(
        body,
        references,
        font_size=14,
        color=NEGRO,
        space_after=13,
        line_spacing=1.0,
    )
    _add_textbox(
        slide,
        Inches(0.78),
        Inches(6.78),
        Inches(11.7),
        Inches(0.25),
        "Formato abreviado basado en APA 7. Fuentes fundacionales de "
        "lógica difusa, inferencia Mamdani y clustering.",
        font_size=10,
        color=GRIS,
        italic=True,
    )


def _slide_closing(prs, stats):
    """Diapositiva 22: cierre y datos de contacto."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_background(slide, AZUL)
    _add_rectangle(slide, 0, 0, SLIDE_WIDTH, Inches(0.12), DORADO)
    _add_rectangle(
        slide, Inches(0.12), 0, Inches(0.09), SLIDE_HEIGHT, DORADO
    )

    _add_textbox(
        slide,
        Inches(0.95),
        Inches(1.2),
        Inches(11.4),
        Inches(0.5),
        "🛡️ FuzzyRisk",
        font_size=20,
        color=DORADO,
        bold=True,
    )
    _add_textbox(
        slide,
        Inches(0.95),
        Inches(2.15),
        Inches(11.4),
        Inches(1.2),
        "Gracias",
        font_size=56,
        color=BLANCO,
        bold=True,
    )
    _add_rectangle(
        slide, Inches(0.98), Inches(3.45), Inches(2.1), Inches(0.05), DORADO
    )
    _add_textbox(
        slide,
        Inches(0.95),
        Inches(3.72),
        Inches(10.8),
        Inches(0.7),
        "¿Preguntas? Conversemos sobre cómo priorizar mejor las alertas.",
        font_size=22,
        color=BLANCO,
    )
    _add_textbox(
        slide,
        Inches(0.95),
        Inches(4.85),
        Inches(10.8),
        Inches(1.3),
        f"{PROJECT_AUTHOR}\n"
        f"{PROJECT_PROGRAM}\n"
        f"{PROJECT_INSTITUTION}\n"
        "Contacto: proyecto FuzzyRisk · TecNM Virtual",
        font_size=15,
        color=BLANCO,
    )
    _add_card(
        slide,
        Inches(9.55),
        Inches(4.82),
        Inches(2.75),
        Inches(1.2),
        f"{stats['count']:,}",
        "alertas priorizadas",
        fill_color=DORADO,
        text_color=AZUL,
        value_size=28,
        label_size=10,
    )
    _add_textbox(
        slide,
        Inches(0.95),
        Inches(6.85),
        Inches(11.5),
        Inches(0.3),
        "FuzzyRisk · Lógica difusa aplicada a la ciberseguridad",
        font_size=10,
        color=DORADO,
    )


# ------------------------------------------------------------- API pública
def _minimal_error_presentation(error):
    """Construye un PPTX de una diapositiva cuando falla la generación."""
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    slide = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BLANCO

    title_box = slide.shapes.add_textbox(
        Inches(0.8), Inches(0.75), Inches(11.7), Inches(0.9)
    )
    title_frame = title_box.text_frame
    title_frame.word_wrap = True
    title_paragraph = title_frame.paragraphs[0]
    title_run = title_paragraph.add_run()
    title_run.text = "FuzzyRisk · Error al generar la presentación"
    title_run.font.name = FONT_NAME
    title_run.font.size = Pt(28)
    title_run.font.bold = True
    title_run.font.color.rgb = AZUL

    message = str(error).strip() or "Error desconocido"
    if len(message) > 900:
        message = message[:900] + "…"
    body_box = slide.shapes.add_textbox(
        Inches(0.8), Inches(1.9), Inches(11.7), Inches(4.5)
    )
    body_frame = body_box.text_frame
    body_frame.word_wrap = True
    body_paragraph = body_frame.paragraphs[0]
    body_run = body_paragraph.add_run()
    body_run.text = (
        "No fue posible construir las 22 diapositivas. Detalle técnico:\n\n"
        + message
    )
    body_run.font.name = FONT_NAME
    body_run.font.size = Pt(16)
    body_run.font.color.rgb = NEGRO

    stream = io.BytesIO()
    presentation.save(stream)
    stream.seek(0)
    return stream.getvalue()


def generate_presentation(df):
    """Genera y devuelve los bytes de la presentación FuzzyRisk de 22 slides.

    Parameters
    ----------
    df : pandas.DataFrame
        Alertas con, al menos, ``Reputacion_IP``, ``Severidad_Evento`` y
        ``Tipo_Ataque``. Las columnas de prioridad se calculan si faltan.

    Returns
    -------
    bytes
        Contenido binario de un archivo ``.pptx``. Ante cualquier excepción
        retorna una presentación mínima de una diapositiva con el error.
    """
    plt.close("all")
    try:
        work = _prepare_dataframe(df)
        stats = _analyze_dataset(work)
        cluster_result = _run_clustering(work)
        stats["cluster"] = cluster_result
        stats["fpc"] = cluster_result.get("fpc")

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        prs.core_properties.title = "FuzzyRisk · Priorización difusa de alertas"
        prs.core_properties.subject = (
            "Sistema experto difuso para ciberseguridad"
        )
        prs.core_properties.author = PROJECT_AUTHOR
        prs.core_properties.comments = (
            "Presentación generada automáticamente a partir del DataFrame "
            "de alertas."
        )

        _slide_cover(prs, stats)                 # 1
        _slide_agenda(prs, stats)                # 2
        _slide_problem(prs, stats)               # 3
        _slide_justification(prs, stats)         # 4
        _slide_objectives(prs, stats)            # 5
        _slide_fuzzy_sets(prs, stats)            # 6
        _slide_set_operations(prs, stats)        # 7
        _slide_variables(prs, stats)             # 8
        _slide_rules(prs, stats)                 # 9
        _slide_fuzzy_relation(prs, stats)        # 10
        _slide_architecture(prs, stats)          # 11
        _slide_surface(prs, stats)               # 12
        _slide_comparison(prs, work, stats)      # 13
        _slide_sugeno_comparison(prs, work, stats)  # 14
        _slide_clustering(prs, stats)            # 15
        _slide_attack_profiles(prs, stats)       # 16
        _slide_dynamic_analysis(prs, stats)      # 17
        _slide_recommendations(prs, stats)       # 18
        _slide_conclusions(prs, stats)           # 19
        _slide_future_work(prs, stats)           # 20
        _slide_references(prs, stats)            # 21
        _slide_closing(prs, stats)               # 22

        stream = io.BytesIO()
        prs.save(stream)
        stream.seek(0)
        return stream.getvalue()
    except Exception as error:
        plt.close("all")
        return _minimal_error_presentation(error)


def generate_presentation_pdf(df):
    """Convierte la presentación PowerPoint de FuzzyRisk en un PDF.

    Parameters
    ----------
    df : pandas.DataFrame
        Alertas utilizadas para construir la presentación.

    Returns
    -------
    bytes
        Contenido binario de un PDF con las diapositivas convertidas. Ante
        cualquier excepción retorna un PDF mínimo de una página con el error.
    """
    from xml.sax.saxutils import escape

    import re

    import pptx
    from pptx.shapes.picture import Picture as PptxPicture
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas
    from reportlab.platypus import (
        Image as ReportLabImage,
        KeepTogether,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table as ReportLabTable,
        TableStyle,
    )

    page_size = landscape(letter)
    margin_x = 1.8 * cm
    margin_y = 1.6 * cm
    available_width = page_size[0] - 2 * margin_x
    available_height = page_size[1] - 2 * margin_y
    max_image_width = 18 * cm
    max_image_height = 10 * cm
    header_height = 1.5 * cm
    footer_line_y = 0.75 * cm

    def _header_footer(canvas, doc):
        """Dibuja la cabecera azul y el pie de página en cada hoja."""
        page_width, page_height = page_size
        canvas.saveState()

        canvas.setFillColor(colors.HexColor("#003366"))
        canvas.rect(
            0,
            page_height - header_height,
            page_width,
            header_height,
            stroke=0,
            fill=1,
        )
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 10)
        canvas.drawString(
            margin_x,
            page_height - 0.93 * cm,
            "FuzzyRisk · Sistemas Difusos Inteligentes",
        )

        canvas.setStrokeColor(colors.HexColor("#C9A961"))
        canvas.setLineWidth(2)
        canvas.line(0, footer_line_y, page_width, footer_line_y)

        canvas.setFillColor(colors.HexColor("#003366"))
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(
            page_width - margin_x,
            0.38 * cm,
            f"Página {doc.page}",
        )
        canvas.restoreState()

    sample_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FRPdfSlideTitle",
        parent=sample_styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#003366"),
        alignment=0,
        spaceAfter=15,
    )
    body_style = ParagraphStyle(
        "FRPdfSlideBody",
        parent=sample_styles["BodyText"],
        fontName="Helvetica",
        fontSize=11,
        leading=16,
        textColor=colors.HexColor("#333333"),
        alignment=TA_JUSTIFY,
        spaceBefore=0,
        spaceAfter=2,
    )
    table_header_style = ParagraphStyle(
        "FRPdfTableHeader",
        parent=body_style,
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        textColor=colors.white,
        alignment=TA_CENTER,
        spaceAfter=0,
    )
    table_body_style = ParagraphStyle(
        "FRPdfTableBody",
        parent=body_style,
        fontName="Helvetica",
        fontSize=9,
        leading=11,
        textColor=colors.black,
        alignment=TA_CENTER,
        spaceAfter=0,
    )

    def _build_image_frame(image, padding=6):
        """Envuelve una imagen en una tabla 1x1 con marco gris claro."""
        frame = ReportLabTable(
            [[image]],
            colWidths=[image.drawWidth + 2 * padding],
        )
        frame.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CCCCCC")),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), padding),
            ("RIGHTPADDING", (0, 0), (-1, -1), padding),
            ("TOPPADDING", (0, 0), (-1, -1), padding),
            ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ]))
        frame.hAlign = "CENTER"
        return frame

    def _fit_slide(flowables, figures):
        """Reduce las imágenes si el conjunto no cabe en una sola página."""
        def _group_height():
            total = 0
            for flowable in flowables:
                _, height = flowable.wrap(
                    available_width, available_height
                )
                total += height
                total += flowable.getSpaceBefore()
                total += flowable.getSpaceAfter()
            return total

        for _ in range(48):
            if _group_height() <= available_height - 24:
                break
            if not figures:
                break
            for figure in figures:
                image = figure["image"]
                image.drawWidth *= 0.92
                image.drawHeight *= 0.92
                flowables[figure["index"]] = _build_image_frame(image)
        return flowables

    buffer = io.BytesIO()
    try:
        pptx_bytes = generate_presentation(df)
        prs = pptx.Presentation(io.BytesIO(pptx_bytes))
        story = []

        for slide_index, slide in enumerate(prs.slides):
            if slide_index:
                story.append(PageBreak())

            slide_story = []
            slide_figures = []
            title_shape = slide.shapes.title
            title_shape_id = (
                title_shape.shape_id if title_shape is not None else None
            )
            if title_shape is not None and title_shape.has_text_frame:
                title_text = title_shape.text_frame.text.strip()
                if title_text:
                    slide_story.append(Spacer(1, 0.5 * cm))
                    slide_story.append(Paragraph(
                        escape(title_text).replace("\n", "<br/>"),
                        title_style,
                    ))
                    slide_story.append(Spacer(1, 0.5 * cm))

            for shape in slide.shapes:
                if shape.shape_id == title_shape_id:
                    continue
                try:
                    if getattr(shape, "has_table", False):
                        rows = []
                        table = shape.table
                        for row_index, row in enumerate(table.rows):
                            cells = []
                            for cell in row.cells:
                                cell_text = (cell.text or "").strip()
                                safe_text = escape(cell_text)
                                safe_text = safe_text.replace("\n", "<br/>")
                                safe_text = safe_text.replace(
                                    "\x0b", "<br/>"
                                )
                                cell_style = (
                                    table_header_style
                                    if row_index == 0
                                    else table_body_style
                                )
                                cells.append(Paragraph(
                                    safe_text or " ", cell_style
                                ))
                            if cells:
                                rows.append(cells)

                        if rows:
                            column_count = max(
                                len(row) for row in rows
                            )
                            for row in rows:
                                while len(row) < column_count:
                                    row.append(Paragraph(
                                        " ", table_body_style
                                    ))
                            column_width = (
                                available_width / column_count
                            )
                            table_flowable = ReportLabTable(
                                rows,
                                colWidths=[column_width] * column_count,
                                repeatRows=1,
                                hAlign="CENTER",
                            )
                            table_commands = [
                                (
                                    "BACKGROUND",
                                    (0, 0),
                                    (-1, 0),
                                    colors.HexColor("#003366"),
                                ),
                                (
                                    "TEXTCOLOR",
                                    (0, 0),
                                    (-1, 0),
                                    colors.white,
                                ),
                                (
                                    "FONTNAME",
                                    (0, 0),
                                    (-1, 0),
                                    "Helvetica-Bold",
                                ),
                                (
                                    "FONTSIZE",
                                    (0, 0),
                                    (-1, -1),
                                    9,
                                ),
                                (
                                    "GRID",
                                    (0, 0),
                                    (-1, -1),
                                    0.5,
                                    colors.HexColor("#CCCCCC"),
                                ),
                                (
                                    "ALIGN",
                                    (0, 0),
                                    (-1, -1),
                                    "CENTER",
                                ),
                                (
                                    "VALIGN",
                                    (0, 0),
                                    (-1, -1),
                                    "MIDDLE",
                                ),
                                (
                                    "LEFTPADDING",
                                    (0, 0),
                                    (-1, -1),
                                    8,
                                ),
                                (
                                    "RIGHTPADDING",
                                    (0, 0),
                                    (-1, -1),
                                    8,
                                ),
                                (
                                    "TOPPADDING",
                                    (0, 0),
                                    (-1, -1),
                                    8,
                                ),
                                (
                                    "BOTTOMPADDING",
                                    (0, 0),
                                    (-1, -1),
                                    8,
                                ),
                            ]
                            if len(rows) > 1:
                                table_commands.append((
                                    "ROWBACKGROUNDS",
                                    (0, 1),
                                    (-1, -1),
                                    [
                                        colors.white,
                                        colors.HexColor("#F5F5F5"),
                                    ],
                                ))
                            table_flowable.setStyle(
                                TableStyle(table_commands)
                            )
                            table_flowable.spaceBefore = 8
                            table_flowable.spaceAfter = 8
                            slide_story.append(table_flowable)
                        continue

                    if isinstance(shape, PptxPicture):
                        image = ReportLabImage(
                            io.BytesIO(shape.image.blob)
                        )
                        slide_width = getattr(prs, "slide_width", 0)
                        slide_height = getattr(prs, "slide_height", 0)
                        if slide_width and slide_height:
                            layout_scale = min(
                                available_width / slide_width,
                                available_height / slide_height,
                            )
                            target_width = shape.width * layout_scale
                            target_height = shape.height * layout_scale
                        else:
                            target_width = image.imageWidth
                            target_height = image.imageHeight
                        scale = min(
                            target_width / image.imageWidth,
                            target_height / image.imageHeight,
                            max_image_width / image.imageWidth,
                            max_image_height / image.imageHeight,
                        )
                        if scale <= 0:
                            scale = 1.0
                        image.drawWidth = image.imageWidth * scale
                        image.drawHeight = image.imageHeight * scale
                        image.hAlign = "CENTER"

                        slide_story.append(Spacer(1, 0.25 * cm))
                        slide_story.append(_build_image_frame(image))
                        slide_figures.append({
                            "index": len(slide_story) - 1,
                            "image": image,
                        })
                        slide_story.append(Spacer(1, 0.25 * cm))
                        continue

                    if getattr(shape, "has_text_frame", False):
                        for paragraph in shape.text_frame.paragraphs:
                            text = paragraph.text.strip()
                            if not text:
                                continue
                            if text.startswith(
                                "FuzzyRisk · Sistema Experto Difuso"
                            ):
                                continue
                            if re.fullmatch(
                                r"\d{1,2}\s*/\s*\d{1,2}", text
                            ):
                                continue
                            safe_text = escape(text)
                            safe_text = safe_text.replace("\n", "<br/>")
                            safe_text = safe_text.replace(
                                "\x0b", "<br/>"
                            )
                            slide_story.append(Paragraph(
                                safe_text, body_style
                            ))
                except Exception:
                    continue

            if slide_story:
                slide_story = _fit_slide(slide_story, slide_figures)
                story.append(KeepTogether(slide_story))

        pdf_doc = SimpleDocTemplate(
            buffer,
            pagesize=page_size,
            leftMargin=margin_x,
            rightMargin=margin_x,
            topMargin=margin_y,
            bottomMargin=margin_y,
            title="FuzzyRisk - Presentación",
            author=PROJECT_AUTHOR,
            onFirstPage=_header_footer,
            onLaterPages=_header_footer,
        )
        pdf_doc.build(
            story,
            onFirstPage=_header_footer,
            onLaterPages=_header_footer,
        )
        return buffer.getvalue()
    except Exception as error:
        error_buffer = io.BytesIO()
        error_title_style = ParagraphStyle(
            "FRPdfErrorTitle",
            parent=sample_styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#003366"),
            alignment=0,
            spaceAfter=10,
        )
        error_body_style = ParagraphStyle(
            "FRPdfErrorBody",
            parent=sample_styles["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=14,
            textColor=colors.black,
        )
        error_message = str(error).strip() or "Error desconocido"
        error_doc = SimpleDocTemplate(
            error_buffer,
            pagesize=page_size,
            leftMargin=margin_x,
            rightMargin=margin_x,
            topMargin=margin_y,
            bottomMargin=margin_y,
            title="FuzzyRisk - Error en la presentación PDF",
            author=PROJECT_AUTHOR,
        )
        error_doc.build([
            Paragraph(
                "FuzzyRisk · Error al generar la presentación PDF",
                error_title_style,
            ),
            Paragraph(escape(error_message), error_body_style),
        ])
        return error_buffer.getvalue()
