"""Gestión y persistencia de alertas de ciberseguridad.

Supabase es el almacenamiento principal. Cuando no hay credenciales o la
conexión falla, el módulo usa ``data/alertas.csv`` como respaldo para permitir
el desarrollo local sin interrumpir la aplicación.
"""

import logging
import math
import os
import random

import numpy as np
import pandas as pd
import streamlit as st
from supabase import create_client, Client

COLUMNS = [
    "ID_Alerta",
    "Reputacion_IP",
    "Severidad_Evento",
    "Tipo_Ataque",
    "Prioridad_Mamdani",
    "Prioridad_MaxProduct",
]

TO_DB = {
    "ID_Alerta": "id_alerta",
    "Reputacion_IP": "reputacion_ip",
    "Severidad_Evento": "severidad_evento",
    "Tipo_Ataque": "tipo_ataque",
    "Prioridad_Mamdani": "prioridad_mamdani",
    "Prioridad_MaxProduct": "prioridad_maxproduct",
}
FROM_DB = {v: k for k, v in TO_DB.items()}
TABLE_NAME = "alertas_ciberseguridad"

TIPOS_ATAQUE = ["Malware", "DDoS", "Phishing", "Fuerza Bruta", "Escaneo Puertos"]

NUMERIC_COLUMNS = [
    "Reputacion_IP",
    "Severidad_Evento",
    "Prioridad_Mamdani",
    "Prioridad_MaxProduct",
]
TEXT_COLUMNS = ["ID_Alerta", "Tipo_Ataque"]

# Tamaños conservadores para evitar payloads demasiado grandes en Supabase.
SUPABASE_BATCH_SIZE = 500
SUPABASE_PAGE_SIZE = 1000

logger = logging.getLogger(__name__)

# Rutas absolutas calculadas desde la ubicación del módulo, para que funcionen
# sin importar el directorio desde el que se ejecute Streamlit.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_FILE = os.path.join(DATA_DIR, "alertas.csv")


def generar_datos_sinteticos(n: int) -> pd.DataFrame:
    """Genera ``n`` alertas de ciberseguridad con valores aleatorios.

    Args:
        n: Cantidad de alertas a generar.

    Returns:
        DataFrame con las columnas de ``COLUMNS`` en el orden exacto. Las
        columnas de prioridad quedan inicializadas en ``0.0`` porque se
        calcularán posteriormente con los motores difusos.
    """
    n = int(n)
    if n <= 0:
        return pd.DataFrame(columns=COLUMNS)

    registros = [
        {
            "ID_Alerta": f"ALERT-{i:04d}",
            "Reputacion_IP": round(random.uniform(0.0, 10.0), 2),
            "Severidad_Evento": round(random.uniform(0.0, 10.0), 2),
            "Tipo_Ataque": random.choice(TIPOS_ATAQUE),
        }
        for i in range(1, n + 1)
    ]

    df = pd.DataFrame(registros)
    df["Prioridad_Mamdani"] = np.zeros(n, dtype=float)
    df["Prioridad_MaxProduct"] = np.zeros(n, dtype=float)
    return df[COLUMNS]


def _get_secret(name: str) -> str | None:
    """Lee un secreto desde Streamlit o desde una variable de entorno."""
    value = None
    try:
        value = st.secrets[name]
    except Exception:
        value = None

    if not value:
        value = os.getenv(name)
    return str(value).strip() if value else None


def _get_supabase_client() -> Client | None:
    """Crea el cliente de Supabase, o devuelve ``None`` sin credenciales."""
    url = _get_secret("SUPABASE_URL")
    key = _get_secret("SUPABASE_KEY") or _get_secret("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Garantiza el esquema, los tipos y el orden de columnas de la app."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Se esperaba un pandas.DataFrame.")

    normalized = df.reindex(columns=COLUMNS).copy()
    for column in NUMERIC_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    for column in TEXT_COLUMNS:
        normalized[column] = (
            normalized[column].fillna("").astype(str).str.strip()
        )
    return normalized.reset_index(drop=True)


def _df_to_db_records(df: pd.DataFrame) -> list[dict]:
    """Convierte un DataFrame de la app a filas con columnas de Supabase."""
    normalized = _normalize_dataframe(df)
    normalized = normalized[normalized["ID_Alerta"].ne("")]
    normalized = normalized.drop_duplicates(subset=["ID_Alerta"], keep="last")

    records = []
    for row in normalized.to_dict(orient="records"):
        record = {}
        for column in COLUMNS:
            if column in TEXT_COLUMNS:
                record[TO_DB[column]] = str(row[column])
                continue

            value = row[column]
            if pd.isna(value):
                value = 0.0
            else:
                value = float(value)
                if not math.isfinite(value):
                    value = 0.0
            record[TO_DB[column]] = value
        records.append(record)
    return records


def _db_rows_to_df(rows: list[dict]) -> pd.DataFrame:
    """Convierte filas de Supabase al esquema esperado por la aplicación."""
    if not rows:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.DataFrame(rows)
    df = df.rename(columns=FROM_DB)
    return _normalize_dataframe(df)


def _fetch_supabase_rows(client: Client) -> list[dict]:
    """Obtiene todas las alertas de Supabase, paginando de 1000 en 1000."""
    rows = []
    start = 0
    while True:
        response = (
            client.table(TABLE_NAME)
            .select("*")
            .order("id_alerta")
            .range(start, start + SUPABASE_PAGE_SIZE - 1)
            .execute()
        )
        page = list(response.data or [])
        rows.extend(page)
        if len(page) < SUPABASE_PAGE_SIZE:
            break
        start += SUPABASE_PAGE_SIZE
    return rows


def _upsert_supabase(client: Client, df: pd.DataFrame) -> None:
    """Inserta o actualiza las alertas en Supabase por lotes."""
    records = _df_to_db_records(df)
    if not records:
        return

    batch_count = math.ceil(len(records) / SUPABASE_BATCH_SIZE)
    for index in range(batch_count):
        batch = records[
            index * SUPABASE_BATCH_SIZE : (index + 1) * SUPABASE_BATCH_SIZE
        ]
        (
            client.table(TABLE_NAME)
            .upsert(batch, on_conflict="id_alerta")
            .execute()
        )


def _read_csv() -> pd.DataFrame:
    """Lee el respaldo local sin modificar el esquema."""
    return pd.read_csv(DATA_FILE, encoding="utf-8")


def _write_csv(df: pd.DataFrame) -> None:
    """Escribe el respaldo local, creando ``data`` si es necesario."""
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(DATA_FILE, index=False, encoding="utf-8")


def load_data() -> tuple[pd.DataFrame, str | None]:
    """Carga las alertas desde Supabase y usa el CSV como respaldo.

    Si Supabase está configurado pero la tabla está vacía, se intenta sembrar
    con el CSV local. Si tampoco existe, se generan y guardan 100 alertas
    sintéticas. Si Supabase no está disponible, se lee ``data/alertas.csv``.

    Returns:
        Tupla ``(df, error)``. Si todo va bien, ``error`` es ``None``. Si
        fallan tanto Supabase como el respaldo local, ``df`` es un DataFrame
        vacío con las columnas de ``COLUMNS`` y ``error`` describe la causa.
    """
    client = None
    remote_error = None

    try:
        client = _get_supabase_client()
        if client is not None:
            rows = _fetch_supabase_rows(client)
            if rows:
                df = _db_rows_to_df(rows)
                try:
                    _write_csv(df)
                except Exception as exc:
                    logger.warning(
                        "No se pudo actualizar el respaldo CSV: %s", exc
                    )
                return df, None
    except Exception as exc:
        remote_error = exc
        client = None
        logger.warning("No se pudo leer Supabase; se usará el CSV: %s", exc)

    try:
        if os.path.exists(DATA_FILE):
            df = _normalize_dataframe(_read_csv())
        else:
            df = generar_datos_sinteticos(100)
            _write_csv(df)

        # Si la consulta remota fue válida pero la tabla estaba vacía, se
        # intenta sembrarla con los datos locales.
        if client is not None:
            try:
                _upsert_supabase(client, df)
                try:
                    _write_csv(df)
                except Exception as exc:
                    logger.warning(
                        "No se pudo actualizar el respaldo CSV: %s", exc
                    )
            except Exception as exc:
                logger.warning(
                    "No se pudo sembrar Supabase; se conserva el CSV: %s", exc
                )

        return df, None
    except Exception as exc:
        detail = str(exc)
        if remote_error is not None:
            detail = f"{detail} | Supabase: {remote_error}"
        return pd.DataFrame(columns=COLUMNS), detail


def save_data(df: pd.DataFrame) -> None:
    """Guarda las alertas en Supabase y mantiene un espejo en CSV.

    Si no hay credenciales o Supabase falla, la escritura se realiza en
    ``data/alertas.csv``. Si el respaldo local tampoco puede escribirse, se
    propaga la excepción para que la interfaz pueda informarla.
    """
    normalized = _normalize_dataframe(df)
    client = None
    remote_error = None

    try:
        client = _get_supabase_client()
    except Exception as exc:
        remote_error = exc
        logger.warning("No se pudo crear el cliente de Supabase: %s", exc)

    if client is not None:
        try:
            _upsert_supabase(client, normalized)
        except Exception as exc:
            remote_error = exc
            logger.warning(
                "No se pudo guardar en Supabase; se usará el CSV: %s", exc
            )

    if client is None or remote_error is not None:
        try:
            _write_csv(normalized)
        except Exception as exc:
            if remote_error is not None:
                raise RuntimeError(
                    f"Supabase: {remote_error} | CSV: {exc}"
                ) from exc
            raise
        return

    # El guardado remoto fue exitoso; el espejo local es best-effort para no
    # convertir un fallo de disco en un fallo de persistencia en la nube.
    try:
        _write_csv(normalized)
    except Exception as exc:
        logger.warning("No se pudo actualizar el respaldo CSV: %s", exc)
