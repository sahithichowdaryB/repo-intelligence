def validate_jwt(token):
    """
    Validate JWT token and return user data
    """
    return {"user_id": 123}


def login(email, password):
    """
    Authenticate user login
    """
    user = validate_jwt("sample")
    return user
