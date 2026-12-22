"""Password hashing, signed tokens and the single access-control rule."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

import jwt

from .models import Chunk, Principal

LEVELS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}


def can_read(user: Principal, chunk: Chunk) -> bool:
    """Admins read everything. Others need BOTH a matching role and enough clearance."""
    if user.is_admin:
        return True
    role_ok = "*" in chunk.allowed_roles or bool(user.roles & chunk.allowed_roles)
    return role_ok and user.clearance >= chunk.classification


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
    return hmac.compare_digest(candidate.hex(), digest)


def issue_token(username: str, secret: str, ttl_minutes: int) -> str:
    now = int(time.time())
    return jwt.encode({"sub": username, "iat": now, "exp": now + ttl_minutes * 60},
                      secret, algorithm="HS256")


def read_token(token: str, secret: str) -> str:
    """Return the username. Roles are re-read from the DB so revocation is immediate."""
    return jwt.decode(token, secret, algorithms=["HS256"],
                      options={"require": ["exp", "sub"]})["sub"]
