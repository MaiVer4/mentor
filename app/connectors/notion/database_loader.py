"""Stub para cargar bases de datos encontradas dentro de páginas de Notion.

Aquí se pueden añadir funciones específicas para iterar `child_database`
y devolver filas como nodos estructurados o registros.
"""

class DatabaseLoader:
    def __init__(self, client):
        self.client = client

    def load_database(self, database_id):
        # Placeholder: implementar paginación y mapeo a modelos
        response = self.client.databases.query(database_id=database_id)
        return response.get("results", [])
