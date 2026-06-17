"""
Seed the VERIDIAN employee database.
  - Inserts Raghav Sharma at EMP-0042 (deterministic, required for demo query)
  - Generates 499 additional employees with Faker (random.seed(42))
  - 12 office locations matching OFFICE_LOCATIONS in ingestion/pipeline.py
  - Assigns random managers (L3+ only)
Run: uv run python -m db.seed
"""

import os
import random
import sys
from datetime import date, timedelta

from faker import Faker
from sqlalchemy.exc import IntegrityError

from db.schema import Base, Employee, get_engine, get_session

DEPARTMENTS = [
    "Engineering", "Product", "Sales", "Marketing",
    "Finance", "HR", "Legal", "Operations",
]

OFFICE_LOCATIONS = [
    "San Francisco, CA", "Austin, TX",      "New York, NY",
    "Seattle, WA",       "Chicago, IL",     "Boston, MA",
    "Denver, CO",        "Atlanta, GA",     "Miami, FL",
    "Dallas, TX",        "Los Angeles, CA", "Portland, OR",
]

SALARY_BANDS = ["L1", "L2", "L3", "L4", "L5"]

RAGHAV = {
    "employee_id":     "EMP-0042",
    "employee_name":   "Raghav Sharma",
    "age":             34,
    "department":      "Engineering",
    "office_location": "Austin, TX",
    "email":           "raghav.sharma@veridian.com",
    "hire_date":       date(2020, 3, 15),
    "salary_band":     "L3",
    "manager_id":      None,
    "is_active":       True,
}

TOTAL_EMPLOYEES = 500


def _make_emp_id(n: int) -> str:
    return f"EMP-{n:04d}"


def _random_date(rng: random.Random, start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=rng.randint(0, delta))


def seed(database_url: str | None = None) -> None:
    if database_url is None:
        from config.settings import settings
        database_url = settings.database_url

    # Ensure ./db/ directory exists for SQLite file
    db_dir = os.path.dirname(database_url.replace("sqlite:///", ""))
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    engine = get_engine(database_url)
    Base.metadata.create_all(engine)

    with get_session(engine) as session:
        if session.query(Employee).count() >= TOTAL_EMPLOYEES:
            print(f"[seed] Database already has {TOTAL_EMPLOYEES}+ rows — skipping.")
            return

        rng = random.Random(42)
        fake = Faker()
        fake.seed_instance(42)

        employees: dict[str, Employee] = {}

        # ── Raghav first (EMP-0042, required for demo) ──────────────────────
        raghav = Employee(**RAGHAV)
        session.add(raghav)
        employees[RAGHAV["employee_id"]] = raghav

        # ── Generate the rest ────────────────────────────────────────────────
        counter = 1
        while len(employees) < TOTAL_EMPLOYEES:
            emp_id = _make_emp_id(counter)
            counter += 1
            if emp_id == RAGHAV["employee_id"]:
                continue  # slot already taken by Raghav

            first = fake.first_name()
            last  = fake.last_name()
            name  = f"{first} {last}"
            dept  = rng.choice(DEPARTMENTS)
            loc   = rng.choice(OFFICE_LOCATIONS)
            band  = rng.choice(SALARY_BANDS)
            age   = rng.randint(22, 65)
            email = f"{first.lower()}.{last.lower()}@veridian.com"
            hire  = _random_date(rng, date(2015, 1, 1), date(2024, 12, 31))

            emp = Employee(
                employee_id=emp_id,
                employee_name=name,
                age=age,
                department=dept,
                office_location=loc,
                email=email,
                hire_date=hire,
                salary_band=band,
                manager_id=None,
                is_active=rng.random() > 0.05,
            )
            session.add(emp)
            employees[emp_id] = emp

        # ── Assign managers (L3+ employees manage L1/L2 in same dept) ──────
        senior = [e for e in employees.values() if e.salary_band in ("L3", "L4", "L5")]
        for emp in employees.values():
            if emp.employee_id == RAGHAV["employee_id"]:
                continue
            if emp.salary_band in ("L1", "L2") and senior:
                same_dept = [s for s in senior if s.department == emp.department and s.employee_id != emp.employee_id]
                pool = same_dept if same_dept else senior
                emp.manager_id = rng.choice(pool).employee_id

        try:
            session.commit()
            print(f"[seed] Inserted {len(employees)} employees. Raghav is EMP-0042.")
        except IntegrityError as e:
            session.rollback()
            print(f"[seed] IntegrityError: {e}")
            sys.exit(1)


if __name__ == "__main__":
    seed()
