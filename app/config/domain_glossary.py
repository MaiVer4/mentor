from typing import List, Dict, Any

# 1. Sinónimos del Dominio (DOMAIN_SYNONYMS)
DOMAIN_SYNONYMS: List[Dict[str, Any]] = [
    {
        "canonical": "operario",
        "synonyms": [
            "operario", "operarios", "empleado", "empleados", "operador", "operadores",
            "responsable del juego", "responsable de juego", "responsables del juego",
            "encargado de atracción", "encargado de atraccion", "encargado de las atracciones",
            "personal de atracciones", "personal de atracción", "personal de atraccion",
            "funcionario de atracción", "funcionario de atraccion", "trabajador", "trabajadores",
            "actor operario", "encargado", "responsable"
        ]
    },
    {
        "canonical": "administrador",
        "synonyms": [
            "administrador", "administradores", "admin", "admins", "gestor", "gestores",
            "supervisor", "supervisores", "coordinador", "coordinadores"
        ]
    },
    {
        "canonical": "taquillero",
        "synonyms": [
            "taquillero", "taquilleros", "vendedor", "vendedores", "cajero", "cajeros",
            "boletería", "boleteria", "ventas", "boletero", "boleteros"
        ]
    },
    {
        "canonical": "arquitectura",
        "synonyms": [
            "arquitectura", "tecnologías", "tecnologias", "tecnología", "tecnologia",
            "backend", "frontend", "base de datos", "database", "db", "componentes", "diseño técnico", "estructura"
        ]
    },
    {
        "canonical": "mantenimiento",
        "synonyms": [
            "mantenimiento", "técnico", "tecnico", "reparaciones", "reparador", "mecánico", "mecanico"
        ]
    },
    {
        "canonical": "seguridad",
        "synonyms": [
            "seguridad", "protección", "arneses", "arnes", "cinturones", "cinturon", "inspección", "inspeccion"
        ]
    }
]

# 2. Términos Estructurales de Notion (STRUCTURAL_TERMS)
STRUCTURAL_TERMS = {
    "child_page", "child_database", "paragraph", "bulleted_list_item", "numbered_list_item",
    "heading_1", "heading_2", "heading_3", "heading_4", "heading_5", "heading_6",
    "table", "table_row", "code", "quote", "callout", "unknown", "root"
}

# 3. Lista Unificada de Stopwords
STOPWORDS = {
    "el", "la", "los", "las", "de", "del", "al", "a", "y", "o", "en", "un", "una", "unos", "unas",
    "que", "qué", "como", "cómo", "cual", "cuál", "quién", "para", "por", "con", "su", "sus",
    "se", "si", "no", "es", "son", "este", "esta", "estos", "estas", "hace", "hacer", "tiene", "sobre",
    "ante", "bajo", "cabe", "contra", "desde", "durante", "entre", "hacia", "hasta", "mediante", 
    "según", "sin", "so", "tras", "versus", "vía"
}

# 4. Términos de Ruido (NOISE_TERMS)
NOISE_TERMS = {
    "anexo", "anexos", "bibliografia", "bibliografía", "plantilla", "plantillas",
    "placeholder", "introduccion", "introducción", "historial", "revision", "revisión",
    "tabla de contenido", "indice", "índice", "plantillas | implementación"
}


# 5. Términos Clave del Dominio (DOMAIN_TERMS)
DOMAIN_TERMS = {
    "operario", "taquillero", "administrador", "atracción", "atraccion",
    "boleta", "ticket", "cronómetro", "cronometro", "aforo"
}

# 6. Vocabulario de Calidad e Ingesta
QUALITY_IMPERATIVES = {
    "mencionar", "agregar", "insertar", "colocar", "escribir", "indicar",
    "describir", "completar", "definir", "especificar", "detallar", "incluir",
    "listar", "enumerar", "añadir", "indique", "describa", "mencione", "escriba",
    "especifique", "complete"
}

QUALITY_DOMAIN_KEYWORDS = {
    "operario", "empleado", "administrador", "taquillero", "atraccion", "atracción",
    "juego", "seguridad", "arnés", "arnes", "cinturón", "cinturon", "tarifa", "ventas",
    "arquitectura", "backend", "frontend", "base de datos", "db", "módulo", "modulo",
    "caso de uso", "requisito", "requerimiento", "especificación", "especificacion",
    "sprint", "fase", "autenticación", "autenticacion", "token", "api", "controlador",
    "acceso", "parque", "ticket", "tarjeta", "transacción"
}

QUALITY_PLACEHOLDER_PATTERN = (
    r"\b(lorem ipsum|placeholder|pendiente|tbd|todo:|por definir|"
    r"por completar|a completar|no definido|sin definir|en construcci[oó]n|"
    r"captura|pantallazo|se agrega|dise[ñn]o provisional|ejemplo de plantilla|ver captura)\b"
)

QUALITY_TEMPLATE_PHRASES = [
    "se agrega un pantallazo",
    "ver captura",
    "indicar aquí",
    "indicar aqui",
    "describir el",
    "detallar el",
    "completar el",
    "ejemplo de cómo",
    "ejemplo de como",
    "insertar imagen",
    "colocar imagen"
]


# 7. Actores y Mapeo de Módulos
VALID_ACTORS = [
    "operario", "desarrollador", "analista", "cliente", "tester", "product owner", "taquillero", "administrador"
]

MODULES_MAP = {
    "m01": ["m01", "inicio y acceso", "autenticación", "autenticacion", "acceso al sistema"],
    "m02": ["m02", "administración y configuración", "administracion y configuracion", "configuración del parque"],
    "m03": ["m03", "gestión de ventas", "gestion de ventas", "emisión de boletas", "emision de boletas"],
    "m04": ["m04", "control operativo", "temporización", "temporizacion"],
    "m05": ["m05", "auditoría, reportes", "auditoria", "reportes", "indicadores financieros"],
    "arquitectura": ["arquitectura", "estructura del sistema", "diseño técnico", "diseño tecnico"],
    "casos de uso": ["casos de uso", "diagrama de casos de uso"],
    "roles": ["roles", "usuarios", "usuarios – roles", "actores"],
    "tecnologías": ["tecnologías", "tecnologias", "frameworks", "backend", "frontend", "angular", "spring boot"],
    "base de datos": ["base de datos", "database", "postgresql", "modelo relacional", "estructura de documentos"]
}

# 8. Patrones de Intenciones de Consulta (INTENT_PATTERNS)
INTENT_PATTERNS = {
    "ROLES": r"\b(operario|taquillero|administrador|empleado|responsabilidades|responsabilidad|funciones|funcion|rol|roles|actor|actores|perfil)\b",
    "ARCHITECTURE": r"\b(arquitectura|tecnolog[ií]a|tecnol[oó]gico|stack|backend|frontend|servidor|jwt|webrtc|hikaricp|concurrencia|acid|mvcc|patr[oó]n|mvc|spa|spring|boot|angular)\b",
    "CASOS_DE_USO": r"\b(caso de uso|casos de uso|diagrama|diagramas|cu-\d+|cu\d+)\b",
    "REQUIREMENTS": r"\b(requisito|requisitos|requerimiento|requerimientos|rf\d+|rnf\d+|funcional|no funcional)\b",
    "BASE_DE_DATOS": r"\b(base de datos|database|bd|postgresql|postgres|tabla|tablas|columna|columnas|modelo de datos|entidad|entidades|relacional|esquema|campo|campos|almacena|almacenar)\b",
    "MODULOS": r"\b(m[oó]dulo|m[oó]dulos|m01|m02|m03|m04|m05|subsistema|subsistemas|componente|componentes)\b",
    "FLUJO_PROCESO": r"\b(flujo|proceso|paso a paso|pasos|procedimiento|recorrido|ciclo|etapa|etapas|secuencia|desde que|hasta que)\b",
    "COMPARACION": r"\b(compara|diferencia|versus|vs|similitud|contraste|distinto|igual|ventaja|desventaja)\b",
    "ANALISIS_META": r"\b(trazabilidad|coherencia|coherente|completa|completo|cobertura|calidad de la documentaci[oó]n|estado de la documentaci[oó]n|est[aá] completa|existe trazabilidad|evalua|evaluar)\b",
}
