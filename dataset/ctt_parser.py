from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class Course:
    """Course with lecture count, teacher, min working days and students."""
    id: str
    teacher_id: str
    n_lectures: int
    min_working_days: int
    n_students: int


@dataclass
class Room:
    """Room and its capacity."""
    id: str
    capacity: int


@dataclass
class Curriculum:
    """Curriculum: courses that must not overlap."""
    id: str
    course_ids: List[str]


@dataclass
class UnavailabilityConstraint:
    """Course unavailable at (day, period)."""
    course_id: str
    day: int
    period: int


@dataclass
class CTTProblem:
    """One ITC2007 instance."""
    name: str
    n_days: int
    periods_per_day: int
    courses: Dict[str, Course] = field(default_factory=dict)
    rooms: Dict[str, Room] = field(default_factory=dict)
    curricula: Dict[str, Curriculum] = field(default_factory=dict)
    unavailability: List[UnavailabilityConstraint] = field(default_factory=list)

    @property
    def n_periods(self) -> int:
        """Days times periods per day."""
        return self.n_days * self.periods_per_day


def parse_ctt(path: str, *, project_to_ud2: bool = False) -> CTTProblem:
    """Parse CTT, or explicitly project ECTT to the ITC2007 UD2 formulation."""
    return parse_ctt_text(Path(path).read_text(), project_to_ud2=project_to_ud2)


def parse_ctt_text(text: str, *, project_to_ud2: bool = False) -> CTTProblem:
    """Parse in-memory instance text (also used by self-contained NPZ archives).

    ECTT building, double-lecture, daily-load and room restrictions are outside
    UD2. Discarding them requires explicit opt-in, never a silent projection.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    header = {}
    i = 0
    while i < len(lines) and ":" in lines[i] and not lines[i].endswith(":"):
        key, _, value = lines[i].partition(":")
        header[key.strip()] = value.strip()
        i += 1

    if any(k in header for k in ("UnavailabilityConstraints", "RoomConstraints", "Min_Max_Daily_Lectures")) and not project_to_ud2:
        raise ValueError("ECTT requires project_to_ud2=True; extended constraints are not represented by UD2")

    problem = CTTProblem(
        name=header["Name"],
        n_days=int(header["Days"]),
        periods_per_day=int(header["Periods_per_day"]),
    )

    section = None
    for line in lines[i:]:
        if line in ("COURSES:", "ROOMS:", "CURRICULA:", "UNAVAILABILITY_CONSTRAINTS:", "ROOM_CONSTRAINTS:"):
            if line == "ROOM_CONSTRAINTS:" and not project_to_ud2:
                raise ValueError("ECTT requires project_to_ud2=True")
            section = line[:-1]
            continue
        if line == "END.":
            break

        parts = line.split()
        if section == "COURSES":
            cid, teacher, n_lect, min_days, n_students = parts[:5] if project_to_ud2 else parts
            problem.courses[cid] = Course(cid, teacher, int(n_lect), int(min_days), int(n_students))
        elif section == "ROOMS":
            rid, capacity = parts[:2] if project_to_ud2 else parts
            problem.rooms[rid] = Room(rid, int(capacity))
        elif section == "CURRICULA":
            qid, n_courses = parts[0], int(parts[1])
            if len(parts) != n_courses + 2:
                raise ValueError(f"Invalid curriculum member count: {qid}")
            problem.curricula[qid] = Curriculum(qid, parts[2:2 + n_courses])
        elif section == "UNAVAILABILITY_CONSTRAINTS":
            cid, day, period = parts
            problem.unavailability.append(UnavailabilityConstraint(cid, int(day), int(period)))

    for key, actual in (("Courses", len(problem.courses)), ("Rooms", len(problem.rooms)),
                        ("Curricula", len(problem.curricula)), ("Constraints", len(problem.unavailability)),
                        ("UnavailabilityConstraints", len(problem.unavailability))):
        if key in header and int(header[key]) != actual:
            raise ValueError(f"Expected {header[key]} {key.lower()}, parsed {actual}")
    return problem
