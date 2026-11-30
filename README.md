# 🛡️ FuzzyRisk

### Sistema Experto Difuso para la Priorización de Alertas en Ciberseguridad

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-green.svg)](https://supabase.com/)
[![scikit-fuzzy](https://img.shields.io/badge/scikit--fuzzy-0.4.2-orange.svg)](https://scikit-fuzzy.readthedocs.io/)

---

## 📚 Información Académica

| Campo | Detalle |
|---|---|
| **Materia** | Sistemas Difusos Inteligentes |
| **Posgrado** | Maestría en Inteligencia Artificial |
| **Institución** | TecNM — Instituto Tecnológico de Tijuana |
| **Docente** | Dr. Oscar Castillo López |
| **Autora** | Selene Rodríguez Avilez |
| **Contacto** | lm26210062@tectijuana.edu.mx |

---

## 🎯 Descripción del Proyecto

**FuzzyRisk** es una aplicación web desarrollada en Streamlit que implementa un **Sistema Experto Difuso (Mamdani)** para priorizar alertas de ciberseguridad. El sistema resuelve el problema de la **"fatiga de alertas"** que afecta a los SOC (Security Operations Centers), donde los analistas reciben miles de alertas diarias y no pueden distinguir fácilmente entre un intento de inicio de sesión fallido (benigno) y un ataque dirigido (crítico).

### Entradas del Sistema
- **Reputación IP** (0 = Mala, 10 = Buena)
- **Severidad del Evento** (0 = Baja, 10 = Crítica)

### Salida del Sistema
- **Prioridad de Atención** (0% = Baja, 100% = Urgente)

---

## 🧠 Unidades Cubiertas del Temario

| Unidad | Tema | Implementación en la App |
|---|---|---|
| **U1** | Introducción a Sistemas Difusos | Principio de Incompatibilidad de Zadeh y problema de la fatiga de alertas. |
| **U2** | Conjuntos Difusos | Funciones de membresía, soporte, núcleo, corte α, punto de cruce, **y operaciones (Unión, Intersección, Complemento)**. |
| **U3** | Lógica y Relaciones Difusas | Matriz 3x3 de reglas IF-THEN, **matriz de relación difusa R(x,y)**, y **composición real Max-Min vs Max-Product**. |
| **U4** | Modelación Difusa | Motor de Inferencia **Mamdani** + **Sugeno (TSK)**, Fuzzificación, Defuzzificación y Superficie 3D. |
| **U5** | Agrupamiento Difuso | Fuzzy C-Means (FCM), **análisis de clústeres por Tipo_Ataque**, y **documentación de Gustafson-Kessel**. |

---

## 🚀 Demo en Vivo

👉 **[Acceder a la aplicación desplegada](https://fuzzyrisk-app-selenekamilah.streamlit.app)**

---

## 💻 Ejecución Local

Sigue estos pasos para correr el proyecto en tu computadora:

### 1. Clonar el repositorio

```bash
git clone https://github.com/selenekamilah-collab/fuzzyrisk-app.git
cd fuzzyrisk-app
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configurar credenciales de Supabase

Crea el archivo .streamlit/secrets.toml y pega tus credenciales:

```toml
SUPABASE_URL = "https://tu-proyecto.supabase.co"
SUPABASE_KEY = "tu-anon-key-de-supabase"
```

### 4. Ejecutar la aplicación

```bash
streamlit run app.py
```

## 📊 Funcionalidades Principales

✅ Carga y generación de datasets sintéticos de alertas.

✅ Visualización interactiva de funciones de membresía.

✅ Editor visual de la matriz de reglas IF-THEN.

✅ Visualización de **relaciones difusas (R: X×Y → [0,1])** con heatmap.

✅ Simulador interactivo de inferencia difusa con sliders.

✅ Comparación interactiva **Mamdani vs Sugeno (TSK)** en la pestaña de Inferencia.

✅ Agrupamiento con Fuzzy C-Means.

✅ Análisis de **perfiles de riesgo cruzando clústeres con Tipo_Ataque**.

✅ **Reporte PDF tipo tesis (~30 páginas)**.

✅ **Presentación PowerPoint (~22 diapositivas)**.

✅ Persistencia en la nube con Supabase (PostgreSQL).

## 🛠️ Stack Tecnológico

| Tecnología | Uso |
|---|---|
| Python 3.11+ | Lenguaje principal |
| Streamlit | Interfaz web interactiva |
| scikit-fuzzy | Lógica difusa (Mamdani, FCM) |
| scikit-learn | Utilidades de clustering |
| **scipy** | Utilidades matemáticas (distancia de Mahalanobis, etc.) |
| matplotlib | Gráficas 2D y 3D |
| reportlab | Generación de reporte PDF |
| python-pptx | Generación de presentación PPTX |
| Supabase | Base de datos PostgreSQL en la nube |
| pandas / numpy | Procesamiento de datos |

## 📄 Documentación Generada

La aplicación genera dinámicamente, adaptándose a los datos actuales en la base de datos:

Reporte de Tesis (PDF): Portada, Resumen, Índice, Introducción, Marco Teórico (con operaciones U2 y relaciones U3), Descripción del Sistema, Resultados (con comparación Mamdani vs Sugeno), Análisis Dinámico, Recomendaciones, Conclusiones y Referencias.

Presentación (PPTX): **~22 diapositivas** con gráficas, tablas y análisis dinámico.

## 📁 Estructura del Proyecto

```text
fuzzyrisk-app/
├── app.py                      # Aplicación principal de Streamlit
├── requirements.txt            # Dependencias del proyecto
├── README.md                   # Este archivo
├── .gitignore                  # Archivos ignorados por Git
├── .streamlit/
│   ├── config.toml            # Configuración de tema
│   └── secrets.toml           # Credenciales (NO se sube a GitHub)
├── assets/
│   ├── logo_tecnm_virtual.png
│   └── logo_maestria_ia.png
├── data/
│   └── alertas.csv            # Backup local del dataset
└── modules/
    ├── __init__.py
    ├── data_manager.py         # Gestión de datos y Supabase
    ├── fuzzy_logic.py          # Conjuntos, Mamdani, Sugeno y relaciones difusas
    ├── fuzzy_clustering.py     # Agrupamiento FCM
    ├── report_generator.py     # Generador de PDF
    └── powerpoint_generator.py # Generador de PPTX
```

## 📧 Contacto

Autora: Selene Rodríguez

Email: lm26210062@tectijuana.edu.mx

Institución: TecNM — Instituto Tecnológico de Tijuana

---

## 🧪 Validación y Pruebas

El proyecto ha sido validado con:

- ✅ **Pruebas unitarias** de las funciones difusas (Mamdani, Sugeno, relaciones).
- ✅ **Comparación cruzada** Mamdani vs Sugeno sobre el mismo dataset (diferencias documentadas).
- ✅ **Verificación de coherencia**: IP buena + severidad baja → prioridad baja; IP mala + severidad crítica → prioridad urgente.
- ✅ **Tests de humo** con `streamlit.testing.v1.AppTest` (0 excepciones).
- ✅ **Validación del PDF y PPTX** generados dinámicamente.

## 🚀 Despliegue

- **Repositorio:** [GitHub - fuzzyrisk-app](https://github.com/selenekamilah-collab/fuzzyrisk-app)
- **App en vivo:** [Streamlit Cloud](https://fuzzyrisk-app-selenekamilah.streamlit.app)
- **Base de datos:** Supabase (PostgreSQL)

## 🎯 Innovación

- Aplicación real en ciberseguridad (SOC), no un ejercicio teórico.
- Integración de **3 motores de inferencia** (Mamdani, Max-Product, Sugeno) en una sola app.
- **Generación automática** de reporte de tesis (~30 páginas) y presentación ejecutiva (~22 diapositivas) adaptadas a los datos actuales.
- **Persistencia en la nube** con Supabase y despliegue en Streamlit Cloud.
- Cobertura **100% del temario** de Sistemas Difusos Inteligentes.

⭐ Proyecto desarrollado para la materia de Sistemas Difusos Inteligentes — Maestría en Inteligencia Artificial, 2026.


---
