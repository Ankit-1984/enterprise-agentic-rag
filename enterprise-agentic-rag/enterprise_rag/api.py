"""FastAPI REST interface. Run: uvicorn enterprise_rag.api:create_app --factory"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import httpx
import jwt
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .loaders import SUPPORTED
from .models import Principal
from .security import LEVELS, can_read, issue_token, read_token
from .service import RAGService

MAX_UPLOAD = 10 * 1024 * 1024


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class UserRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=8, max_length=128)
    roles: list[str]
    clearance: str = "internal"


def create_app(service: RAGService | None = None) -> FastAPI:
    service = service or RAGService()
    settings = service.settings
    if len(settings.secret_key) < 32:
        raise RuntimeError("Set RAG_SECRET_KEY to a random string of at least 32 characters")
    app = FastAPI(title="Enterprise Agentic RAG", version="1.0.0")
    bearer = HTTPBearer()

    def current_user(cred: HTTPAuthorizationCredentials = Depends(bearer)) -> Principal:
        try:
            name = read_token(cred.credentials, settings.secret_key)
        except jwt.PyJWTError:
            raise HTTPException(401, "Invalid or expired token")
        user = service.store.get_principal(name)
        if not user:
            raise HTTPException(401, "Unknown user")
        return user

    def admin(user: Principal = Depends(current_user)) -> Principal:
        if not user.is_admin:
            raise HTTPException(403, "Admin role required")
        return user

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/login")
    def login(body: LoginRequest):
        user = service.store.authenticate(body.username, body.password)
        if not user:
            service.store.audit(body.username, "login_failed", {})
            raise HTTPException(401, "Invalid credentials")
        return {"access_token": issue_token(user.username, settings.secret_key,
                                            settings.token_ttl_minutes), "token_type": "bearer"}

    @app.post("/ask")
    def ask(body: AskRequest, user: Principal = Depends(current_user)):
        try:
            return service.ask(body.question, user).to_dict()
        except httpx.HTTPError:
            raise HTTPException(502, "The language model service is unavailable")

    @app.get("/documents")
    def documents(user: Principal = Depends(current_user)):
        visible = {c.doc_id for c in service.retriever.view(user).chunks}
        return [d for d in service.store.list_documents() if d["id"] in visible]

    @app.post("/documents", status_code=201)
    def upload(file: UploadFile = File(...), roles: str = Form(...),
               classification: str = Form("internal"), user: Principal = Depends(admin)):
        name = Path(file.filename or "").name  # strips any client-supplied directories
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(415, f"Supported types: {sorted(SUPPORTED)}")
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "File too large")
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            doc_id, count = service.ingest_file(
                tmp, roles.split(","), classification,
                Path(name).stem.replace("_", " ").title(), name)
        except Exception as exc:
            raise HTTPException(422, f"Could not ingest file: {exc}")
        finally:
            os.unlink(tmp)
        service.store.audit(user.username, "ingest", {"doc_id": doc_id, "source": name})
        return {"id": doc_id, "chunks": count}

    @app.delete("/documents/{doc_id}")
    def delete(doc_id: str, user: Principal = Depends(admin)):
        if not service.store.delete_document(doc_id):
            raise HTTPException(404, "No such document")
        service.store.audit(user.username, "delete", {"doc_id": doc_id})
        return {"deleted": doc_id}

    @app.post("/users", status_code=201)
    def add_user(body: UserRequest, user: Principal = Depends(admin)):
        if body.clearance not in LEVELS:
            raise HTTPException(422, f"clearance must be one of {sorted(LEVELS)}")
        service.store.add_user(body.username, body.password, body.roles, LEVELS[body.clearance])
        service.store.audit(user.username, "add_user", {"username": body.username})
        return {"username": body.username}

    @app.get("/audit")
    def audit(limit: int = 100, user: Principal = Depends(admin)):
        return service.store.audit_log(min(max(limit, 1), 1000))

    return app
