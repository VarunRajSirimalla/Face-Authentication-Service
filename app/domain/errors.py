"""Domain errors. `code` is the machine-readable value clients (HRMS/Flutter) switch on."""


class FaceError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class NotEnrolled(FaceError):
    def __init__(self, employee_id: str):
        super().__init__("NOT_ENROLLED", f"No face templates for employee '{employee_id}'", 404)
