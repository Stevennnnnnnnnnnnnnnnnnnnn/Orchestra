"""Explicit model digest admission for local Ollama inference.

This checks server-reported manifests before model requests. It cannot attest
native parser safety or the files behind the server.
"""
import json
import re
from pathlib import Path

from .inference import ModelFailure, OllamaRuntime


def normalize_digest(value):
    if not isinstance(value, str):
        raise ValueError("A SHA-256 digest is required")
    digest = value.removeprefix("sha256:").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("A SHA-256 digest is required")
    return digest


def load_admission(path):
    path = Path(path)
    if path.stat().st_size > 65536:
        raise ValueError("Admission file too large")
    rows = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(rows, dict) or not 1 <= len(rows) <= 64:
        raise ValueError("Admission requires a model-to-digest mapping")
    return {name: normalize_digest(digest) for name, digest in rows.items()}


class AdmittedRuntime(OllamaRuntime):
    def __init__(self, endpoint, admitted, timeout=60):
        super().__init__(endpoint, timeout)
        self.admitted = {name: normalize_digest(digest) for name, digest in admitted.items()}
        if not self.admitted:
            raise ValueError("No admitted model")

    def check_model(self, name):
        rows = super().request("/api/tags", timeout=5).get("models", [])
        for row in rows:
            if row.get("name") != name:
                continue
            if row.get("remote_host") or "cloud" in name.lower():
                break
            try:
                if normalize_digest(row.get("digest")) == self.admitted.get(name):
                    return
            except ValueError:
                break
        raise ModelFailure("model_not_admitted")

    def discover(self):
        models = super().discover()
        return [model for model in models if model.name in self.admitted
                and model.digest.removeprefix("sha256:").lower() == self.admitted[model.name]]

    def request(self, path, body=None, timeout=None):
        if path in ("/api/chat", "/api/generate", "/api/embed"):
            if not isinstance(body, dict) or body.get("model") not in self.admitted:
                raise ModelFailure("model_not_admitted")
            self.check_model(body["model"])
        elif path not in ("/api/tags", "/api/show", "/api/ps"):
            raise ModelFailure("operation_not_admitted")
        return super().request(path, body, timeout)
