from dataclasses import dataclass
from typing import List


@dataclass(slots=True)
class EvaluationItem:
    id: str
    question: str
    expected_keywords: List[str]
    description: str = ""


class EvaluationDataset:
    @staticmethod
    def default() -> List[EvaluationItem]:
        return [
            EvaluationItem(
                id="operario_responsabilidades",
                question="¿Qué responsabilidades tiene el operario?",
                expected_keywords=[
                    "operario",
                    "responsabilidades",
                    "atracción",
                    "ticket",
                    "tiempo",
                ],
            ),
            EvaluationItem(
                id="administrador_requisitos",
                question="¿Cuáles son los requisitos funcionales del administrador?",
                expected_keywords=[
                    "administrador",
                    "requisitos",
                    "roles",
                    "gestión",
                    "seguridad",
                ],
            ),
            EvaluationItem(
                id="sprint2_historias",
                question="¿Qué historias pertenecen al Sprint 2?",
                expected_keywords=[
                    "Sprint 2",
                    "historias",
                    "requisitos",
                    "tareas",
                ],
            ),
            EvaluationItem(
                id="base_datos_tablas",
                question="¿Qué tablas tiene la base de datos?",
                expected_keywords=[
                    "tabla",
                    "usuario",
                    "venta",
                    "ticket",
                    "atraccion",
                ],
            ),
            EvaluationItem(
                id="backend_tecnologias",
                question="¿Qué tecnologías usa el backend?",
                expected_keywords=[
                    "Spring Boot",
                    "PostgreSQL",
                    "API REST",
                    "Java",
                ],
            ),
            EvaluationItem(
                id="autenticacion_usuarios",
                question="¿Cómo se autentican los usuarios?",
                expected_keywords=[
                    "autenticación",
                    "token",
                    "JWT",
                    "credenciales",
                ],
            ),
            EvaluationItem(
                id="flujo_compra_boleta",
                question="¿Cuál es el flujo de compra de una boleta?",
                expected_keywords=[
                    "taquilla",
                    "ticket",
                    "venta",
                    "cliente",
                    "pago",
                ],
            ),
            EvaluationItem(
                id="firebase_funcion",
                question="¿Qué hace Firebase en el sistema?",
                expected_keywords=[
                    "Firebase",
                    "autenticación",
                    "servicio",
                    "base de datos",
                ],
            ),
            EvaluationItem(
                id="tiempo_nino_registro",
                question="¿Dónde se registra el tiempo del niño?",
                expected_keywords=[
                    "tiempo",
                    "niño",
                    "registro",
                    "atracción",
                ],
            ),
            EvaluationItem(
                id="product_backlog_definicion",
                question="¿Qué es el Product Backlog?",
                expected_keywords=[
                    "Product Backlog",
                    "tareas",
                    "prioridad",
                    "Scrum",
                ],
            ),
            EvaluationItem(
                id="auditoria_modulo",
                question="¿Qué funciones tiene el módulo de auditoría?",
                expected_keywords=[
                    "auditoría",
                    "reportes",
                    "trazabilidad",
                    "historial",
                ],
            ),
            EvaluationItem(
                id="manual_pruebas",
                question="¿Qué contiene el plan de pruebas?",
                expected_keywords=[
                    "pruebas",
                    "casos",
                    "verificación",
                    "documento",
                ],
            ),
            EvaluationItem(
                id="roles_usuarios",
                question="¿Qué tipos de usuarios existen en el sistema?",
                expected_keywords=[
                    "administrador",
                    "taquillero",
                    "operario",
                    "usuario",
                ],
            ),
            EvaluationItem(
                id="seguridad_sistema",
                question="¿Cómo se maneja la seguridad del sistema?",
                expected_keywords=[
                    "seguridad",
                    "cifrado",
                    "JWT",
                    "roles",
                    "acceso",
                ],
            ),
            EvaluationItem(
                id="legal_proteccion_datos",
                question="¿Qué aspectos legales se deben cumplir?",
                expected_keywords=[
                    "ley",
                    "protección de datos",
                    "Ley 1581",
                    "normativa",
                ],
            ),
            EvaluationItem(
                id="manual_usuario_objetivo",
                question="¿Cuál es el objetivo del manual de usuario?",
                expected_keywords=[
                    "manual de usuario",
                    "instrucciones",
                    "uso",
                    "roles",
                ],
            ),
            EvaluationItem(
                id="requisitos_implementacion",
                question="¿Qué requisitos de configuración se necesitan?",
                expected_keywords=[
                    "requisitos",
                    "software",
                    "hardware",
                    "configuración",
                ],
            ),
            EvaluationItem(
                id="evaluacion_scrum",
                question="¿Qué espera el Scrum Master del backlog?",
                expected_keywords=[
                    "Scrum Master",
                    "backlog",
                    "prioridad",
                    "historias",
                ],
            ),
            EvaluationItem(
                id="modelo_datos",
                question="¿Cuál es el modelo relacional o la estructura de datos?",
                expected_keywords=[
                    "modelo relacional",
                    "entidad",
                    "tabla",
                    "datos",
                ],
            ),
            EvaluationItem(
                id="entrega_documentacion",
                question="¿Qué documentación se describe en la entrega final?",
                expected_keywords=[
                    "documentación",
                    "entrega",
                    "manual",
                    "revisión",
                ],
            ),
        ]
