from app.core.document import Document


class DocumentValidator:

    VALID_TYPES = {
        "paragraph",
        "heading_1",
        "heading_2",
        "heading_3",
        "heading_4",
        "heading_5",
        "heading_6",
        "callout",
        "quote",
        "table",
        "table_row",
        "code",
        "bulleted_list_item",
        "numbered_list_item",
        "child_page",
        "child_database",
    }

    INVALID_TYPES = {
        "column_list",
        "column",
        "divider",
        "unsupported",
        "bookmark",
        "table_of_contents",
        "image",
        "video",
    }

    def validate(self, document: Document) -> bool:
        doc_type = document.metadata.get("type") or document.metadata.get("document_type")

        if doc_type in self.INVALID_TYPES:
            return False

        if doc_type not in self.VALID_TYPES:
            return False

        if not document.text and not doc_type.startswith("heading") and doc_type not in {"child_page", "child_database"}:
            return False

        return True
