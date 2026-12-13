"""HR system tools. Here backed by a synthetic JSON file; swap for your HRIS API."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Employee:
    employee_id: str
    name: str
    manager: str
    annual_leave_balance: int
    sick_leave_balance: int


class EmployeeDirectory:
    def __init__(self, employees: dict[str, Employee]) -> None:
        self._employees = employees

    @classmethod
    def from_json(cls, path: Path) -> "EmployeeDirectory":
        rows = json.loads(path.read_text("utf-8"))
        return cls({r["employee_id"]: Employee(**r) for r in rows})

    def get(self, employee_id: str) -> Employee | None:
        return self._employees.get(employee_id)

    def balance(self, employee_id: str, leave_type: str) -> int:
        emp = self._employees[employee_id]
        return emp.sick_leave_balance if leave_type == "sick" else emp.annual_leave_balance

    def deduct(self, employee_id: str, leave_type: str, days: int) -> int:
        emp = self._employees[employee_id]
        if leave_type == "sick":
            emp.sick_leave_balance -= days
            return emp.sick_leave_balance
        emp.annual_leave_balance -= days
        return emp.annual_leave_balance
