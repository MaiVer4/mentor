import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any


class ManifestService:
    def __init__(self, manifest_path: str | None = None):
        self.manifest_path = manifest_path or os.path.join(os.getcwd(), "storage", "manifest.json")

    def load_manifest(self) -> dict[str, Any]:
        if not os.path.exists(self.manifest_path):
            return self.default_manifest()

        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        return manifest

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["last_sync"] = datetime.now(timezone.utc).isoformat() + "Z"
        manifest["hash"] = self._compute_manifest_hash(manifest)
        os.makedirs(os.path.dirname(self.manifest_path), exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)

    def default_manifest(self) -> dict[str, Any]:
        return {
            "last_sync": None,
            "embedding_model": None,
            "vector_store": None,
            "documents": {},
            "chunks": {},
            "documents_count": 0,
            "chunks_count": 0,
            "hash": None,
        }

    def _compute_manifest_hash(self, manifest: dict[str, Any]) -> str:
        safe_manifest = {k: v for k, v in manifest.items() if k != "hash"}
        raw = json.dumps(safe_manifest, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
