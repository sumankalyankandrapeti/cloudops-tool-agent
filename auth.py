import os
from dataclasses import dataclass
import jwt
from jwt import PyJWKClient
from jwt.exceptions import InvalidTokenError


class AuthenticationError(Exception):
    """Raised when identity cannot be cryptographically verified."""


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: str
    auth_provider: str
    groups: tuple[str, ...] = ()


class CognitoOIDCVerifier:
    """Verifies Amazon Cognito / OIDC JWTs via JWKS (RS256).

    Never trusts a browser-submitted user_id string.
    Required env vars when AUTH_MODE=cognito (or oidc):
      - OIDC_ISSUER_URL (e.g. https://cognito-idp.us-east-1.amazonaws.com/us-east-1_XXXX)
      - OIDC_CLIENT_ID  (Cognito App Client ID / OIDC audience)
    """

    def __init__(
        self,
        *,
        issuer_url: str | None = None,
        client_id: str | None = None,
        jwks_client=None,
    ):
        self.issuer_url = (issuer_url or os.getenv("OIDC_ISSUER_URL", "")).rstrip("/")
        self.client_id = client_id or os.getenv("OIDC_CLIENT_ID", "")
        if not self.issuer_url or not self.client_id:
            raise AuthenticationError(
                "OIDC_ISSUER_URL and OIDC_CLIENT_ID must be configured when AUTH_MODE=cognito/oidc."
            )
        self.jwks_url = f"{self.issuer_url}/.well-known/jwks.json"
        self._jwks_client = jwks_client or PyJWKClient(self.jwks_url, cache_keys=True)

    def verify_bearer_token(self, token: str | None) -> AuthenticatedUser:
        if not token or not token.strip():
            raise AuthenticationError("Missing authentication token.")
        cleaned = token.strip()
        if cleaned.lower().startswith("bearer "):
            cleaned = cleaned[7:].strip()

        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(cleaned)
            claims = jwt.decode(
                cleaned,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer_url,
                options={"verify_aud": False, "require": ["sub", "iss", "exp"]},
            )
        except InvalidTokenError as exc:
            raise AuthenticationError(f"Invalid or expired JWT: {exc}") from exc
        except Exception as exc:
            raise AuthenticationError(f"Unable to verify JWT signature: {exc}") from exc

        # Cognito ID tokens carry 'aud'; Access tokens carry 'client_id'
        token_use = claims.get("token_use")
        aud = claims.get("aud")
        cid = claims.get("client_id")
        if token_use == "access":
            if cid != self.client_id:
                raise AuthenticationError("Token client_id mismatch.")
        elif aud != self.client_id and cid != self.client_id:
            raise AuthenticationError("Token audience/client_id mismatch.")

        sub = str(claims["sub"])
        email = str(claims.get("email") or sub)
        raw_groups = claims.get("cognito:groups") or claims.get("groups") or []
        groups = tuple(str(g) for g in raw_groups)

        return AuthenticatedUser(
            user_id=sub,
            email=email,
            auth_provider="cognito_oidc",
            groups=groups,
        )


def authenticate_user(bearer_token: str | None = None) -> AuthenticatedUser:
    """Returns a verified identity based on AUTH_MODE.

    - AUTH_MODE=cognito / oidc: Fail-closed JWT verification via JWKS.
    - AUTH_MODE=local_demo (default): Uses fixed server env LOCAL_DEMO_USER (never user-typed!).
    """
    mode = os.getenv("AUTH_MODE", "local_demo").lower()
    if mode in {"cognito", "oidc"}:
        verifier = CognitoOIDCVerifier()
        return verifier.verify_bearer_token(bearer_token)

    if mode == "local_demo":
        demo_email = os.getenv("LOCAL_DEMO_USER", "local-demo@example.com")
        return AuthenticatedUser(
            user_id=demo_email,
            email=demo_email,
            auth_provider="local_demo",
            groups=("sre-demo",),
        )

    raise AuthenticationError(f"Unsupported AUTH_MODE='{mode}'. Use 'cognito', 'oidc', or 'local_demo'.")
