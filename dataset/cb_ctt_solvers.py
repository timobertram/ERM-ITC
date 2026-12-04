"""Seeded feasibility trials and validated UD2 reference optimization.

Ported from ucsp_diff-itc. Uses this repository's native CTTProblem.
The exporter independently cross-checks references with evaluate_assignment.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
import math
import os
import random
from pathlib import Path
import subprocess
import time


def _unavailable(problem):
    return tuple((u.course_id, u.day * problem.periods_per_day + u.period) for u in problem.unavailability)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_assignment(problem, assignment):
    """Strictly validate a complete UD2 assignment and return its soft cost."""
    expected = {f'{c.id}#{i}' for c in problem.courses.values() for i in range(c.n_lectures)}
    if set(assignment) != expected:
        raise ValueError('Missing or extra lecture assignments')
    room_capacity = {r.id: r.capacity for r in problem.rooms.values()}
    blocked = set(_unavailable(problem))
    memberships = {c.id: [q.id for q in problem.curricula.values()
                                if c.id in q.course_ids] for c in problem.courses.values()}
    room_used, teacher_used, curriculum_used = set(), set(), set()
    occupied = defaultdict(set)
    capacity = working_days = stability = 0
    for c in problem.courses.values():
        days, rooms, periods = set(), set(), set()
        for i in range(c.n_lectures):
            a = assignment[f'{c.id}#{i}']
            p, r = a['period'], a['room']
            if not isinstance(p, int) or not 0 <= p < problem.n_periods or r not in room_capacity:
                raise ValueError('Invalid period or room')
            if ((c.id, p) in blocked or p in periods or (r, p) in room_used
                    or (c.teacher_id, p) in teacher_used
                    or any((q, p) in curriculum_used for q in memberships[c.id])):
                raise ValueError('Hard constraint violation')
            periods.add(p)
            days.add(p // problem.periods_per_day)
            rooms.add(r)
            room_used.add((r, p))
            teacher_used.add((c.teacher_id, p))
            for q in memberships[c.id]:
                curriculum_used.add((q, p))
                occupied[q].add(p)
            capacity += max(0, c.n_students - room_capacity[r])
        working_days += 5 * max(0, c.min_working_days - len(days))
        stability += max(0, len(rooms) - 1)
    isolated = 0
    for periods in occupied.values():
        for p in periods:
            previous = p % problem.periods_per_day > 0 and p - 1 in periods
            following = p % problem.periods_per_day < problem.periods_per_day - 1 and p + 1 in periods
            isolated += not (previous or following)
    return capacity + working_days + 2 * isolated + stability


def feasible_reference(problem, seed: int, attempts: int = 20):
    """Deterministic bounded greedy search; successful labels satisfy H1-H4.

    Prefer capacity-fitting rooms and distinct working days, but do not claim
    soft optimality. This is also an empirical ease filter, independent of a net.
    """
    rng = random.Random(seed)
    room_ids = list(problem.rooms)
    room_capacities = [r.capacity for r in problem.rooms.values()]
    memberships = {c.id: {q.id for q in problem.curricula.values()
                                if c.id in q.course_ids} for c in problem.courses.values()}
    unavailable = {c.id: {p for cid, p in _unavailable(problem) if cid == c.id}
                   for c in problem.courses.values()}
    for attempt in range(attempts):
        room_used, teacher_used, curriculum_used = set(), set(), set()
        assignment = {}
        courses = sorted(problem.courses.values(), key=lambda c:
                         (-len(memberships[c.id]), -len(unavailable[c.id]), rng.random()))
        for course in courses:
            days_used = set()
            rooms = sorted(range(len(problem.rooms)), key=lambda r:
                           (max(0, course.n_students - room_capacities[r]), rng.random()))
            for lecture in range(course.n_lectures):
                periods = list(range(problem.n_periods))
                rng.shuffle(periods)
                periods.sort(key=lambda p: p // problem.periods_per_day in days_used)
                chosen = None
                for p in periods:
                    if p in unavailable[course.id] or (course.teacher_id, p) in teacher_used:
                        continue
                    if any((q, p) in curriculum_used for q in memberships[course.id]):
                        continue
                    for r in rooms:
                        if (r, p) not in room_used:
                            chosen = p, r
                            break
                    if chosen is not None:
                        break
                if chosen is None:
                    break
                p, r = chosen
                assignment[f"{course.id}#{lecture}"] = {
                    "period": p, "room": room_ids[r]}
                room_used.add((r, p))
                teacher_used.add((course.teacher_id, p))
                curriculum_used.update((q, p) for q in memberships[course.id])
                days_used.add(p // problem.periods_per_day)
            if chosen is None:
                break
        if len(assignment) == sum(c.n_lectures for c in problem.courses.values()):
            return assignment, attempt + 1
    return None


def trial_seed(seed, trial):
    # Distinct seeds; independent of worker count, task completion order and failures.
    return (seed + trial * 104729) % (2**32)


def greedy_trial(problem, seed):
    result = feasible_reference(problem, seed, attempts=1)
    if result is None:
        return None
    assignment = result[0]
    return {'assignment': assignment, 'soft_objective': score_assignment(problem, assignment)}


def solve_cp_sat(problem, seed, seconds):
    from ortools import __version__
    from ortools.sat.python import cp_model
    start = time.monotonic()
    model = cp_model.CpModel()
    periods, rooms = {}, {}
    room_ids = list(problem.rooms)
    nr = len(room_ids)
    blocked = set(_unavailable(problem))
    for c in problem.courses.values():
        allowed = [p for p in range(problem.n_periods) if (c.id, p) not in blocked]
        if not allowed and c.n_lectures:
            return {'status': 'INFEASIBLE', 'reason': 'empty period domain', 'version': __version__}
        for i in range(c.n_lectures):
            key = f'{c.id}#{i}'
            periods[key] = model.new_int_var_from_domain(cp_model.Domain.from_values(allowed), 'p_' + key)
            rooms[key] = model.new_int_var(0, nr - 1, 'r_' + key)
        for i in range(c.n_lectures - 1):
            model.add(periods[f'{c.id}#{i}'] < periods[f'{c.id}#{i+1}'])
    model.add_all_different([periods[k] * nr + rooms[k] for k in periods])
    for teacher in {c.teacher_id for c in problem.courses.values()}:
        model.add_all_different([periods[f'{c.id}#{i}'] for c in problem.courses.values()
                                 if c.teacher_id == teacher for i in range(c.n_lectures)])
    courses = {c.id: c for c in problem.courses.values()}
    for q in problem.curricula.values():
        model.add_all_different([periods[f'{cid}#{i}'] for cid in q.course_ids
                                 for i in range(courses[cid].n_lectures)])
    error = model.validate()
    if error:
        raise ValueError(error)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed % (2**31 - 1)
    status = solver.solve(model)
    result = {'status': solver.status_name(status), 'version': __version__,
              'solver_seconds': solver.wall_time, 'elapsed_seconds': time.monotonic() - start,
              'seed': solver.parameters.random_seed, 'workers': 1, 'limit_seconds': seconds,
              'objective': 'hard feasibility only'}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        assignment = {k: {'period': solver.value(p), 'room': room_ids[solver.value(rooms[k])]}
                      for k, p in periods.items()}
        result.update(assignment=assignment, soft_objective=score_assignment(problem, assignment))
    return result


def write_ectt(problem, path):
    """Encode the already-projected UD2 problem without changing its semantics."""
    lines = [f'Name: {problem.name}', f'Courses: {len(problem.courses)}',
             f'Rooms: {len(problem.rooms)}', f'Days: {problem.n_days}',
             f'Periods_per_day: {problem.periods_per_day}', f'Curricula: {len(problem.curricula)}',
             f'Min_Max_Daily_Lectures: 0 {problem.periods_per_day}',
             f'UnavailabilityConstraints: {len(_unavailable(problem))}', 'RoomConstraints: 0', 'COURSES:']
    lines += [f'{c.id} {c.teacher_id} {c.n_lectures} {c.min_working_days} {c.n_students} 0'
              for c in problem.courses.values()]
    lines += ['ROOMS:'] + [f'{r.id} {r.capacity} 0' for r in problem.rooms.values()]
    lines += ['CURRICULA:'] + [f'{q.id} {len(q.course_ids)} ' + ' '.join(q.course_ids)
                             for q in problem.curricula.values()]
    lines += ['UNAVAILABILITY_CONSTRAINTS:'] + [f'{c} {p // problem.periods_per_day} {p % problem.periods_per_day}'
                                              for c, p in _unavailable(problem)]
    lines += ['ROOM_CONSTRAINTS:', 'END.']
    Path(path).write_text('\n'.join(lines) + '\n')


def read_timetable(problem, path):
    assignment, counts = {}, Counter()
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith(('Cost:', 'Time:', 'Violations:')):
            continue
        cid, room, day, slot = line.split()
        day, slot = int(day), int(slot)
        if not 0 <= day < problem.n_days or not 0 <= slot < problem.periods_per_day:
            raise ValueError('Invalid day or within-day period')
        assignment[f'{cid}#{counts[cid]}'] = {'room': room, 'period': day * problem.periods_per_day + slot}
        counts[cid] += 1
    score_assignment(problem, assignment)
    return assignment


@dataclass(frozen=True)
class SolverConfig:
    greedy_trials: int = 20
    greedy_workers: int = 1
    cp_sat_workers: int = 1
    cp_sat_seconds: float = 30
    soft_solver: str | None = None
    soft_seconds: int = 10

    def validate(self):
        if min(self.greedy_trials, self.greedy_workers, self.cp_sat_workers, self.soft_seconds) < 1:
            raise ValueError('Trial counts, worker counts and soft time limit must be positive')
        if not math.isfinite(self.cp_sat_seconds) or self.cp_sat_seconds <= 0:
            raise ValueError('CP-SAT time limit must be positive')
        if self.soft_solver and not os.access(self.soft_solver, os.X_OK):
            raise ValueError(f'Soft solver is not executable: {self.soft_solver}; run scripts/build_cb_ctt_solver.py')


def optimize_soft(problem, initial, seed, config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    instance, start, output = directory / 'input.ectt', directory / 'initial.out', directory / 'optimized.out'
    write_ectt(problem, instance)
    start.write_text(''.join(f'{c.id} {initial[f"{c.id}#{i}"]["room"]} '
                            f'{initial[f"{c.id}#{i}"]["period"] // problem.periods_per_day} '
                            f'{initial[f"{c.id}#{i}"]["period"] % problem.periods_per_day}\n'
                            for c in problem.courses.values() for i in range(c.n_lectures)))
    binary = Path(config.soft_solver).resolve()
    provenance = binary.with_suffix(binary.suffix + '.build.json')
    build = json.loads(provenance.read_text()) if provenance.exists() else {}
    binary_hash = file_hash(binary)
    warm_start = build.get('binary_sha256') == binary_hash and build.get('pipeline_patch_version') == 1
    if not warm_start and any(c.min_working_days > c.n_lectures for c in problem.courses.values()):
        raise ValueError('Unpatched solver silently changes minimum working days; use the provided build script')
    command = [str(binary), '--main::instance', str(instance.resolve()), '--main::method', 'BHC-KSAtb',
               '--main::seed', str(seed % (2**32)), '--main::timeout', str(config.soft_seconds),
               '--main::output_file', str(output.resolve()),
               '--KSAtb::start_temperature', '5.394', '--KSAtb::min_temperature', '0.069',
               '--KSAtb::cooling_rate', '0.988', '--KSAtb::neighbors_accepted_ratio', '0.133']
    if warm_start:
        command += ['--main::init_state', str(start.resolve())]
    # Upstream's MWD-biased move assumes a violating course has two lectures
    # on one day. An unattainable requirement can violate that assumption;
    # disable only this search bias while retaining the exact soft objective.
    if any(c.min_working_days > min(c.n_lectures, problem.n_days) for c in problem.courses.values()):
        command += ['--main::mwd_bias', '0']
    result = {'binary_sha256': binary_hash, 'build': build, 'warm_start': bool(warm_start),
              'seed': seed % (2**32), 'budget_seconds': config.soft_seconds,
              'process_timeout_seconds': config.soft_seconds + 2,
              'initial_soft_objective': score_assignment(problem, initial), 'command': command}
    begin = time.monotonic()
    score_assignment(problem, initial)
    with (directory / 'stdout.log').open('w') as stdout, (directory / 'stderr.log').open('w') as stderr:
        try:
            proc = subprocess.run(command, stdout=stdout, stderr=stderr,
                                  timeout=config.soft_seconds + 2, check=False)
            result.update(status='FINISHED' if proc.returncode == 0 else 'ERROR', returncode=proc.returncode)
        except subprocess.TimeoutExpired:
            result['status'] = 'TIMEOUT'
    result['elapsed_seconds'] = time.monotonic() - begin
    assignment = None
    if output.exists():
        try:
            assignment = read_timetable(problem, output)
            result['solver_soft_objective'] = score_assignment(problem, assignment)
            for line in output.read_text().splitlines():
                if line.startswith('Cost:'):
                    result['solver_reported_soft_objective'] = float(line.split(':', 1)[1])
                    if result['solver_reported_soft_objective'] != result['solver_soft_objective']:
                        raise ValueError('C++ solver and independent soft objective disagree')
            result['validated_feasible'] = True
        except (ValueError, KeyError) as error:
            assignment = None
            result.update(status='INVALID_OUTPUT', error=str(error))
    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return assignment, result


class SolverPipeline:
    """Bounded process pools; CP-SAT always uses one search worker per instance."""
    def __init__(self, config):
        config.validate()
        self.config = config

    def __enter__(self):
        from ortools.sat.python import cp_model  # fail before generating any candidates
        context = multiprocessing.get_context('spawn')
        self.greedy_pool = ProcessPoolExecutor(self.config.greedy_workers, mp_context=context)
        self.cp_pool = ProcessPoolExecutor(self.config.cp_sat_workers, mp_context=context)
        return self

    def __exit__(self, *exc):
        self.greedy_pool.shutdown(wait=True, cancel_futures=True)
        self.cp_pool.shutdown(wait=True, cancel_futures=True)

    def solve_batch(self, items, artifact_root):
        """Items contain problem, seed, id, and optionally an existing assignment.

        Complete every fixed-budget trial, including after the first success.
        Submit all CP fallbacks before waiting, preserving input order in output.
        """
        jobs = [[self.greedy_pool.submit(greedy_trial, item['problem'], trial_seed(item['seed'], t))
                 for t in range(self.config.greedy_trials)] for item in items]
        evaluated = []
        for item, futures in zip(items, jobs):
            trials = [f.result() for f in futures]
            successes = [r for r in trials if r is not None]
            best = min(successes, key=lambda r: r['soft_objective']) if successes else None
            metadata = {'greedy': {'trials': len(trials), 'successes': len(successes),
                                   'success_rate': len(successes) / len(trials),
                                   'difficulty': 1 - len(successes) / len(trials),
                                   'trial_seeds': [trial_seed(item['seed'], t) for t in range(len(trials))],
                                   'successful_trials': [t for t, r in enumerate(trials) if r is not None]},
                        'feasibility_source': 'greedy' if best else None}
            existing = item.get('assignment')
            if existing is not None:
                cost = score_assignment(item['problem'], existing)
                metadata['existing_soft_objective'] = cost
                if best is None or cost < best['soft_objective']:
                    best = {'assignment': existing, 'soft_objective': cost}
                    metadata['feasibility_source'] = 'existing_reference'
            # Also audit greedy failures when an existing witness is available.
            cp = None if successes else self.cp_pool.submit(solve_cp_sat, item['problem'],
                                                            item['seed'], self.config.cp_sat_seconds)
            evaluated.append((item, best, metadata, cp))
        results = []
        for item, best, metadata, cp in evaluated:
            if cp is not None:
                solved = cp.result()
                assignment = solved.pop('assignment', None)
                metadata['cp_sat'] = solved
                if assignment is not None and (best is None or solved['soft_objective'] < best['soft_objective']):
                    best = {'assignment': assignment, 'soft_objective': solved['soft_objective']}
                    metadata['feasibility_source'] = 'cp_sat'
                if best is not None and solved['status'] == 'INFEASIBLE':
                    raise ValueError('CP-SAT contradicts a validated reference')
            if best is None:
                metadata['status'] = metadata['cp_sat']['status']
                results.append({'assignment': None, **metadata})
                continue
            assignment = best['assignment']
            metadata['initial_soft_objective'] = best['soft_objective']
            if self.config.soft_solver:
                optimized, report = optimize_soft(item['problem'], assignment, item['seed'], self.config,
                                                   Path(artifact_root) / item['id'])
                metadata['soft_solver'] = report
                if optimized is not None and report['solver_soft_objective'] < best['soft_objective']:
                    assignment = optimized
            metadata.update(status='FEASIBLE', reference_soft_objective=score_assignment(item['problem'], assignment))
            results.append({'assignment': assignment, **metadata})
        return results
