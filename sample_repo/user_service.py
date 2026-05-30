class UserService:

    def create_user(self, name, email):
        return {
            "name": name,
            "email": email,
        }

    def get_user(self, id):
        return {"id": id}
