class UserService:

    def create_user(self, name, email):
        user = {
            "id": f"USR-{hash(email)}",
            "name": name,
            "email": email,
            "is_active": True,
        }

        DATABASE[email] = user
        return user

    def get_user(self, user_id):
        for user in DATABASE.values():
            if user["id"] == user_id:
                return user

        return None