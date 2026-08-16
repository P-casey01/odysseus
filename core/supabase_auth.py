"""Supabase Auth integration — validates Supabase JWTs and maps to Odysseus users.

This module provides:
  - SupabaseJWTValidator: validates Supabase access tokens against the JWT secret
  - SupabaseAuthMiddleware: Starlette middleware that intercepts Supabase JWTs
    from cookies/headers and authenticates the request
  - Helper functions to auto-provision Odysseus users from Supabase users

Design:
  - Supabase JWTs are signed with the GOTRUE_JWT_SECRET (HMAC-SHA256)
  - The middleware checks for a `sb-access-token` cookie or
    `Authorization: Bearer <supabase_jwt>` header
  - On valid JWT, it maps the Supabase user email to an Odysseus username
    (lowercased email prefix, or a custom mapping in auth.json)
  - Auto-creates the Odysseus user on first login if it doesn't exist
  - Falls through to the existing cookie/session auth if no Supabase token is present
"""

import os
import time
import logging
import json
import secrets as _secrets
from typing import Optional, Dict, Any, Tuple
from pathlib import Path

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Lazily imported so the module doesn't crash if jwt isn't installed yet
_PyJWT = None


def _get_pyjwt():
    global _PyJWT
    if _PyJWT is None:
        import jwt as _jwt
        _PyJWT = _jwt
    return _PyJWT


# Cookie name Supabase JS SDK uses for the access token
SUPABASE_ACCESS_COOKIE = "sb-access-token"
# Fallback cookie names used by some Supabase client configs
SUPABASE_ACCESS_COOKIE_ALT = "supabase-access-token"

# Env vars read by this module
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
SUPABASE_JWT_SECRET = os.getenv("SUPABASE_JWT_SECRET", "")

# Whether Supabase auth integration is enabled
SUPABASE_AUTH_ENABLED = bool(SUPABASE_JWT_SECRET) and bool(SUPABASE_URL)

# Cache for Supabase user info: user_id -> {email, username, ...}
# TTL of 5 minutes to avoid hitting Supabase API on every request
_USER_CACHE: Dict[str, Tuple[Dict, float]] = {}
_USER_CACHE_TTL = 300  # 5 minutes


def _validate_supabase_jwt(token: str) -> Optional[Dict[str, Any]]:
    """Validate a Supabase JWT and return the claims, or None if invalid."""
    if not SUPABASE_JWT_SECRET:
        return None
    try:
        jwt = _get_pyjwt()
        # Supabase JWTs are HS256 signed with the JWT secret
        claims = jwt.decode(
            token,
            SUPABASE_JWT_SECRET,
            algorithms=["HS256"],
            options={
                "verify_aud": False,  # Supabase sets aud to "authenticated"
                "verify_iss": False,  # Issuer is the Supabase auth URL
            },
        )
        return claims
    except Exception as e:
        logger.debug(f"Supabase JWT validation failed: {e}")
        return None


def _get_supabase_user(token: str) -> Optional[Dict[str, Any]]:
    """Fetch user info from Supabase using the access token.
    Uses the /auth/v1/user endpoint via Kong."""
    if not SUPABASE_URL:
        return None
    # Check cache first
    try:
        claims = _validate_supabase_jwt(token)
        if claims and claims.get("sub"):
            user_id = claims["sub"]
            cached = _USER_CACHE.get(user_id)
            if cached and (time.time() - cached[1]) < _USER_CACHE_TTL:
                return cached[0]
    except Exception:
        pass

    try:
        headers = {
            "apikey": SUPABASE_ANON_KEY,
            "Authorization": f"Bearer {token}",
        }
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(
                f"{SUPABASE_URL}/auth/v1/user",
                headers=headers,
            )
        if resp.status_code == 200:
            user_data = resp.json()
            # Cache it
            uid = user_data.get("id", "")
            if uid:
                _USER_CACHE[uid] = (user_data, time.time())
            return user_data
    except Exception as e:
        logger.debug(f"Failed to fetch Supabase user: {e}")
    return None


def _email_to_username(email: str) -> str:
    """Convert an email to a safe Odysseus username (lowercased, prefix before @)."""
    username = email.split("@")[0].strip().lower()
    # Sanitize: only allow alphanumerics, dots, underscores, hyphens
    username = "".join(c if c.isalnum() or c in "._-" else "" for c in username)
    if not username:
        username = "supabase_user"
    return username


def _ensure_odysseus_user(auth_manager, username: str, email: str, supabase_user_id: str) -> Optional[str]:
    """Ensure an Odysseus user exists for a Supabase user.
    Auto-creates the user if it doesn't exist. Returns the Odysseus username."""
    # Check if user already exists
    if username in auth_manager.users:
        return username

    # Try to auto-create
    try:
        # Generate a random secure password — the user authenticates via
        # Supabase, not via Odysseus's own password system, so this is just
        # to satisfy the AuthManager.create_user requirement
        random_password = _secrets.token_hex(32)
        ok = auth_manager.create_user(username, random_password, is_admin=False)
        if ok:
            logger.info(f"Auto-created Odysseus user '{username}' from Supabase (email={email}, supabase_id={supabase_user_id})")
            # Store Supabase mapping in user metadata
            # (auth.json users dict gets extra fields)
            try:
                with auth_manager._config_lock:
                    user_data = auth_manager._config.get("users", {}).get(username, {})
                    user_data["supabase_id"] = supabase_user_id
                    user_data["supabase_email"] = email
                    user_data["auth_provider"] = "supabase"
                    auth_manager._config["users"][username] = user_data
                    auth_manager._save()
            except Exception as e:
                logger.warning(f"Failed to store Supabase mapping for '{username}': {e}")
            return username
        else:
            # Race condition — user was created by another request
            if username in auth_manager.users:
                return username
    except Exception as e:
        logger.error(f"Failed to auto-create Odysseus user '{username}': {e}")
    return None


def _find_user_by_supabase_id(auth_manager, supabase_id: str) -> Optional[str]:
    """Find an Odysseus user by their Supabase ID (stored in auth metadata)."""
    for username, data in auth_manager.users.items():
        if data.get("supabase_id") == supabase_id:
            return username
    return None


def authenticate_supabase_request(request: Request, auth_manager) -> Optional[str]:
    """
    Check if the request carries a valid Supabase JWT and return the
    corresponding Odysseus username, or None if no Supabase auth is present.

    This is meant to be called from the existing AuthMiddleware BEFORE
    the cookie/session check, so Supabase JWTs are tried first.
    """
    if not SUPABASE_AUTH_ENABLED:
        return None

    # Check for Supabase access token in cookies
    token = None
    for cookie_name in (SUPABASE_ACCESS_COOKIE, SUPABASE_ACCESS_COOKIE_ALT):
        token = request.cookies.get(cookie_name)
        if token:
            break

    # Check Authorization header (but not for Odysseus API tokens — those start with "ody_")
    if not token:
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer ") and not auth_header.startswith("Bearer ody_"):
            token = auth_header[7:]

    if not token:
        return None

    # Validate the JWT
    claims = _validate_supabase_jwt(token)
    if not claims:
        logger.debug("Supabase JWT present but invalid — falling through to cookie auth")
        return None

    supabase_user_id = claims.get("sub")
    if not supabase_user_id:
        return None

    # Check if token is expired
    exp = claims.get("exp")
    if exp and time.time() > exp:
        logger.debug("Supabase JWT expired — falling through to cookie auth")
        return None

    # First, try to find an existing Odysseus user by Supabase ID
    username = _find_user_by_supabase_id(auth_manager, supabase_user_id)

    if not username:
        # Need to fetch user info to get the email
        user_info = _get_supabase_user(token)
        if user_info and user_info.get("email"):
            email = user_info["email"]
            username = _email_to_username(email)
            username = _ensure_odysseus_user(auth_manager, username, email, supabase_user_id)
        else:
            # Can't determine username — use Supabase user ID as fallback
            username = f"sb_{supabase_user_id[:8]}"
            username = _ensure_odysseus_user(auth_manager, username, f"{supabase_user_id}@supabase", supabase_user_id)

    return username


class SupabaseAuthMiddleware(BaseHTTPMiddleware):
    """Middleware that authenticates requests via Supabase JWT.

    When a valid Supabase JWT is found (cookie or Authorization header),
    the request's `request.state.current_user` is set to the mapped
    Odysseus username and `request.state.supabase_auth = True`.

    When no Supabase JWT is present, the middleware is a pass-through
    and the existing cookie/session auth in AuthMiddleware handles it.
    """

    def __init__(self, app, auth_manager=None):
        super().__init__(app)
        self.auth_manager = auth_manager

    async def dispatch(self, request: Request, call_next):
        if not SUPABASE_AUTH_ENABLED:
            return await call_next(request)

        # Don't interfere with CORS preflight
        from core.middleware import is_cors_preflight
        if is_cors_preflight(request.method, request.headers):
            return await call_next(request)

        # Try Supabase auth
        if self.auth_manager is None:
            self.auth_manager = getattr(request.app.state, "auth_manager", None)

        if self.auth_manager:
            username = await _async_supabase_auth(request, self.auth_manager)
            if username:
                request.state.current_user = username
                request.state.api_token = False
                request.state.supabase_auth = True
                return await call_next(request)

        # Fall through to existing auth
        return await call_next(request)


async def _async_supabase_auth(request: Request, auth_manager) -> Optional[str]:
    """Async wrapper to run Supabase auth in a thread."""
    import asyncio
    return await asyncio.to_thread(authenticate_supabase_request, request, auth_manager)


def get_supabase_login_url(redirect_to: str = "/") -> str:
    """Get the Supabase-hosted login URL or return None if not configured."""
    if not SUPABASE_URL:
        return None
    # For self-hosted Supabase, the auth UI is at /auth/v1/ but the hosted
    # login page is typically served by the frontend app. For now, return
    # the API base so the frontend can handle the OAuth flow.
    return f"{SUPABASE_URL}/auth/v1/authorize?redirect_to={redirect_to}"