import hashlib
import jwt
from datetime import datetime, timezone


SECRET_KEY = "super-secret-key"


def validate_jwt(token):
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=["HS256"],
        )

        expiration = datetime.fromtimestamp(
            payload["exp"],
            tz=timezone.utc,
        )

        if expiration < datetime.now(timezone.utc):
            return {
                "valid": False,
                "reason": "Token expired try again",
            }

        return {
            "valid": True,
            "user_id": payload["user_id"],
            "roles": payload.get("roles", []),
        }

    except jwt.InvalidTokenError:
        return {
            "valid": False,
            "reason": "Invalid token",
        }


def login(email, password):
    """Authenticate a user with email/password and return a signed JWT."""
    users = {
        "admin@example.com": {
            "password_hash": hashlib.sha256(
                "admin123".encode()
            ).hexdigest(),
            "user_id": 1,
            "roles": ["admin"],
        }
    }

    user = users.get(email)

    if not user:
        return {
            "success": False,
            "message": "User not found",
        }

    password_hash = hashlib.sha256(
        password.encode()
    ).hexdigest()

    if password_hash != user["password_hash"]:
        return {
            "success": False,
            "message": "Invalid credentials",
        }

    token = jwt.encode(
        {
            "user_id": user["user_id"],
            "roles": user["roles"],
            "exp": datetime.now(
                timezone.utc
            ).timestamp()
            + 3600,
        },
        SECRET_KEY,
        algorithm="HS256",
    )

    validation_result = validate_jwt(token)

    return {
        "success": True,
        "token": token,
        "validation": validation_result,
    }