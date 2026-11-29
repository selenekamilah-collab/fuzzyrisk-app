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
| **U1** | Introducción a Sistemas Difusos | Justificación con el Principio de Incompatibilidad de Zadeh y el problema de la fatiga de alertas. |
| **U2** | Conjuntos Difusos | Funciones de membresía (triangular/trapezoidal), cálculo de Soporte, Núcleo, Corte α y Punto de Cruce. |
| **U3** | Lógica y Relaciones Difusas | Matriz 3x3 de reglas IF-THEN, relación difusa y comparación Max-Min vs Max-Product. |
| **U4** | Modelación Difusa | Motor de Inferencia Mamdani, Fuzzificación, Defuzzificación (Centroide) y Superficie de Decisión 3D. |
| **U5** | Agrupamiento Difuso | Algoritmo Fuzzy C-Means (FCM) para descubrir perfiles de riesgo y cálculo del Coeficiente FPC. |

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
2. Crear entorno virtual e instalar dependencias
bash
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
3. Configurar credenciales de Supabase
Crea el archivo .streamlit/secrets.toml y pega tus credenciales:

toml
SUPABASE_URL = "https://tu-proyecto.supabase.co"
SUPABASE_KEY = "tu-anon-key-de-supabase"
4. Ejecutar la aplicación
bash
streamlit run app.py
📊 Funcionalidades Principales
✅ Carga y generación de datasets sintéticos de alertas.

✅ Visualización interactiva de funciones de membresía.

✅ Editor visual de la matriz de reglas IF-THEN.

✅ Simulador interactivo de inferencia difusa con sliders.

✅ Agrupamiento con Fuzzy C-Means.

✅ Generación de Reporte PDF tipo tesis (26+ páginas).

✅ Generación de Presentación PowerPoint (18 diapositivas).

✅ Persistencia en la nube con Supabase (PostgreSQL).

🛠️ Stack Tecnológico
Tecnología	Uso
Python 3.11+	Lenguaje principal
Streamlit	Interfaz web interactiva
scikit-fuzzy	Lógica difusa (Mamdani, FCM)
scikit-learn	Utilidades de clustering
matplotlib	Gráficas 2D y 3D
reportlab	Generación de reporte PDF
python-pptx	Generación de presentación PPTX
Supabase	Base de datos PostgreSQL en la nube
pandas / numpy	Procesamiento de datos
📄 Documentación Generada
La aplicación genera dinámicamente, adaptándose a los datos actuales en la base de datos:

Reporte de Tesis (PDF): Portada, Resumen, Índice, Introducción, Marco Teórico, Descripción del Sistema, Resultados, Análisis Dinámico, Recomendaciones, Conclusiones y Referencias.

Presentación (PPTX): 18 diapositivas con gráficas, tablas y análisis dinámico.

📁 Estructura del Proyecto
text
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
    ├── fuzzy_logic.py          # Conjuntos y motor de inferencia
    ├── fuzzy_clustering.py     # Agrupamiento FCM
    ├── report_generator.py     # Generador de PDF
    └── powerpoint_generator.py # Generador de PPTX
📧 Contacto
Autora: Selene Rodríguez

Email: lm26210XXX@tectijuana.edu.mx

Institución: TecNM — Instituto Tecnológico de Tijuana

⭐ Proyecto desarrollado para la materia de Sistemas Difusos Inteligentes — Maestría en Inteligencia Artificial, 2026.

text

---

### 📋 PASO 2: Subir el README a GitHub

Una vez guardado el archivo en VS Code, ejecuta en la terminal (asegúrate de estar en `C:\fuzzyrisk-app`):

```powershell
git add README.md
git commit -m "Docs: Agregar README profesional del proyecto"
git push
📋 PASO 3: Verificar en GitHub
Entra a https://github.com/selenekamilah-collab/fuzzyrisk-app y recarga la página. Ahora deberías ver el README renderizado con todos los badges, tablas y la estructura del proyecto. Se verá como la portada oficial de tu repositorio.