from typing import Optional

from app.domain.errors import NotEnrolled


class ManageUseCase:
    """Enrollment status + consent withdrawal."""

    def __init__(self, repo, log):
        self.repo, self.log = repo, log

    def status(self, employee_id: str) -> dict:
        info = self.repo.info(employee_id)
        if not info:
            raise NotEnrolled(employee_id)
        return info

    def delete(self, employee_id: str, request_id: Optional[str] = None) -> int:
        n = self.repo.delete_employee(employee_id)
        if n == 0:
            raise NotEnrolled(employee_id)
        self.log.record(request_id, employee_id, "delete", "DELETED", None, None, None)
        return n
