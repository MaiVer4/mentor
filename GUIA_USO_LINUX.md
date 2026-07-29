# 🐧 Guía de Despliegue y Uso de Mentor-IA en Linux

Esta guía proporciona instrucciones paso a paso para desplegar, configurar y utilizar **Mentor-IA** desde cero en un entorno **Linux** (o **WSL2 en Windows**).

---

## 📋 Prerrequisitos en Linux

Antes de comenzar, asegúrate de tener instalado **Git**, **Python 3.10+**, `pip` y el módulo `python3-venv`.

En distribuciones basadas en Ubuntu / Debian, ejecuta en tu terminal:

```bash
sudo apt update
sudo apt install -y git python3 python3-pip python3-venv
```

---

## 1️⃣ Clonar el Repositorio de GitHub

Abre tu terminal y clona el repositorio oficial a tu máquina local:

```bash
git clone https://github.com/MaiVer4/mentor.git
cd mentor
```

---

## 2️⃣ Crear y Activar el Entorno Virtual (Venv)

Para aislar las dependencias del proyecto, crea y activa un entorno virtual de Python:

```bash
# Crear el entorno virtual en la carpeta venv
python3 -m venv venv

# Activar el entorno virtual
source venv/bin/activate
```

> 💡 **Nota:** Cada vez que abras una nueva terminal para trabajar en este proyecto, recuerda ejecutar `source venv/bin/activate`. Verás `(venv)` al inicio del indicador de la terminal.

---

## 3️⃣ Instalar las Dependencias

Con el entorno virtual activado, actualiza `pip` e instala todas las librerías necesarias:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4️⃣ Configurar las Variables de Entorno (`.env`)

Mentor-IA utiliza **OpenRouter** para la generación con modelos de lenguaje y **Notion** como fuente de documentación.

Crea un archivo `.env` en la raíz del proyecto:

```bash
nano .env
```

Agrega tus credenciales en el archivo `.env`:

```env
# Clave API de OpenRouter (requerido para la generación de respuestas)
OPENROUTER_API_KEY=tu_api_key_de_openrouter_aqui

# Credenciales de Notion (para extraer e indexar la documentación)
NOTION_API_KEY=tu_api_key_de_notion_aqui
NOTION_PAGE_ID=tu_page_id_o_database_id_de_notion
```

Guarda los cambios (`Ctrl + O`, presiona `Enter` y sal con `Ctrl + X`).

---

## 5️⃣ Indexar la Documentación en ChromaDB

El sistema debe conectarse a Notion, parsear los bloques, generar los fragmentos (chunks) y guardarlos vectorialmente en `storage/chroma/`:

```bash
python3 -m app.main reindex
```

*Este proceso creará los embeddings vectoriales de la documentación y dejará la base de conocimiento lista.*

---

## 6️⃣ Formas de Uso de Mentor-IA

Mentor-IA ofrece dos modos principales de uso desde la línea de comandos:

### 💬 Opción A: Modo Chat Interactivo (Recomendado)
Permite mantener una conversación continua tipo chat interactivo sin necesidad de reiniciar la app en cada consulta:

```bash
python3 -m app.main chat
```

**Comandos especiales dentro del chat:**
* `/debug` — Activa o desactiva la vista detallada de recuperación (scores, fragmentos recuperados, intención detectada).
* `/limpiar` — Limpia la pantalla de la terminal.
* `/salir` — Finaliza la sesión del chat.

---

### ❓ Opción B: Consulta Única (CLI)
Para realizar una consulta rápida directa desde la terminal:

```bash
python3 -m app.main ask "¿Cuáles son los módulos principales del sistema?"
```

#### Modo Debug (Inspección Interna)
Si deseas ver cómo funciona el clasificador de intenciones, los fragmentos exactos recuperados con sus puntajes y el prompt generado:

```bash
python3 -m app.main ask "¿Cómo funciona la base de datos?" --debug
```

---

## 7️⃣ Ejecución de Pruebas y Evaluación (Opcional)

Mentor-IA incluye herramientas de validación para garantizar respuestas precisas y libres de alucinaciones.

### A. Suite de Pruebas E2E
Ejecuta la batería de pruebas del sistema:

```bash
chmod +x run_rag_tests.sh
./run_rag_tests.sh
```
*Los resultados detallados se guardarán en `resultados_pruebas_rag.txt`.*

### B. Evaluador de Métricas (Benchmark)
Para medir precisión, recall, F1, MRR y NDCG frente al dataset de evaluación:

```bash
python3 -m app.main benchmark
```
*Generará un reporte detallado en `storage/evaluation_report.json`.*

---

## 🛠 Resumen de Comandos Rápidos

| Acción | Comando |
| :--- | :--- |
| **Activar entorno** | `source venv/bin/activate` |
| **Reindexar Notion** | `python3 -m app.main reindex` |
| **Iniciar Chat Interactivo** | `python3 -m app.main chat` |
| **Pregunta Directa** | `python3 -m app.main ask "Tu pregunta"` |
| **Ejecutar Pruebas E2E** | `./run_rag_tests.sh` |
