"""SQLAlchemy ORM schema for VERIDIAN employee database."""

from datetime import date

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    ForeignKey,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship


class Base(DeclarativeBase):
    pass


class Employee(Base):
    __tablename__ = "employees"

    employee_id     = Column(String(8),   primary_key=True)           # "EMP-0001"
    employee_name   = Column(String(100), nullable=False)
    age             = Column(Integer,     nullable=False)              # 22-65
    department      = Column(String(50),  nullable=False)
    office_location = Column(String(100), nullable=False)             # "Austin, TX"
    email           = Column(String(150), nullable=False)
    hire_date       = Column(Date,        nullable=False)
    salary_band     = Column(String(10),  nullable=False)             # L1-L5
    manager_id      = Column(
        String(8),
        ForeignKey("employees.employee_id"),
        nullable=True,
    )
    is_active       = Column(Boolean, default=True)

    subordinates = relationship(
        "Employee",
        primaryjoin="Employee.manager_id == Employee.employee_id",
        foreign_keys="[Employee.manager_id]",
        back_populates="manager_rel",
    )
    manager_rel = relationship(
        "Employee",
        primaryjoin="Employee.manager_id == Employee.employee_id",
        foreign_keys="[Employee.manager_id]",
        back_populates="subordinates",
        remote_side="Employee.employee_id",
    )

    def to_dict(self) -> dict:
        return {
            "employee_id":     self.employee_id,
            "employee_name":   self.employee_name,
            "age":             self.age,
            "department":      self.department,
            "office_location": self.office_location,
            "email":           self.email,
            "hire_date":       str(self.hire_date),
            "salary_band":     self.salary_band,
            "manager_id":      self.manager_id,
            "is_active":       self.is_active,
        }


def get_engine(database_url: str):
    return create_engine(database_url, connect_args={"check_same_thread": False})


def init_db(database_url: str):
    """Create all tables."""
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    return engine


def get_session(engine) -> Session:
    return Session(engine)
