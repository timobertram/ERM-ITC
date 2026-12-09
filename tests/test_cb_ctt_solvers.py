from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

from dataset.ctt_parser import Course, Curriculum, CTTProblem, Room, UnavailabilityConstraint, parse_ctt
from dataset.ctt_archive import read_archive
from dataset.cb_ctt_solvers import (
    SolverConfig, SolverPipeline, greedy_trial, optimize_soft, read_timetable,
    score_assignment, solve_cp_sat, write_ectt,
)
from scripts.prepare_cb_ctt_publication import enhance_curriculum, fingerprint, sha256


def bottleneck():
    # B is ordered first by curriculum degree; choosing slot 0 strands A.
    return CTTProblem('bottleneck', 1, 2,
                      {c: Course(c, 'T' + c, 1, 1, 30) for c in ('A', 'B', 'C')},
                      {r: Room(r, 10) for r in ('R1', 'R2')},
                      {'AB': Curriculum('AB', ['A', 'B']), 'BC': Curriculum('BC', ['B', 'C'])},
                      [UnavailabilityConstraint('A', 0, 1)])


def test_cp_sat_rescues_greedy_and_does_not_make_capacity_hard():
    problem = bottleneck()
    assert any(greedy_trial(problem, s) is None for s in range(10))
    assert any(greedy_trial(problem, s) is not None for s in range(10))
    result = solve_cp_sat(problem, 7, 5)
    assert result['status'] in {'FEASIBLE', 'OPTIMAL'}
    assert result['workers'] == 1
    assert score_assignment(problem, result['assignment']) == 60  # unavoidable soft room deficit
    impossible = replace(problem, courses={k: replace(c, teacher_id='same') for k, c in problem.courses.items()})
    assert solve_cp_sat(impossible, 7, 5)['status'] == 'INFEASIBLE'
    assert solve_cp_sat(problem, 7, 1e-9)['status'] == 'UNKNOWN'


def test_parallel_trials_have_fixed_budget_and_reproduce_across_worker_counts(tmp_path):
    problem = bottleneck()
    outputs = []
    for workers in (1, 2):
        with SolverPipeline(SolverConfig(greedy_trials=12, greedy_workers=workers, cp_sat_workers=workers)) as pipeline:
            outputs.append(pipeline.solve_batch([{'problem': problem, 'seed': 42, 'id': 'case'}], tmp_path)[0])
    assert outputs[0] == outputs[1]
    stats = outputs[0]['greedy']
    assert stats['trials'] == 12
    assert len(set(stats['trial_seeds'])) == 12
    assert 0 < stats['successes'] < 12
    assert stats['success_rate'] == stats['successes'] / 12


def test_fallback_statuses_and_existing_witness_survive_unknown(tmp_path):
    problem = bottleneck()
    fail_seed = next(s for s in range(10) if greedy_trial(problem, s) is None)
    item = {'problem': problem, 'seed': fail_seed, 'id': 'case'}
    with SolverPipeline(SolverConfig(greedy_trials=1, cp_sat_workers=2)) as pipeline:
        result = pipeline.solve_batch([item, {**item, 'id': 'other'}], tmp_path)
    assert all(r['feasibility_source'] == 'cp_sat' for r in result)
    with SolverPipeline(SolverConfig(greedy_trials=1, cp_sat_seconds=1e-9)) as pipeline:
        unknown, retained = pipeline.solve_batch([item, {**item, 'assignment': result[0]['assignment']}], tmp_path)
    assert unknown['status'] == 'UNKNOWN' and unknown['assignment'] is None
    assert retained['status'] == 'FEASIBLE' and retained['cp_sat']['status'] == 'UNKNOWN'


def test_ectt_adapter_preserves_ud2_and_strictly_checks_timetables(tmp_path):
    problem = bottleneck()
    problem = replace(problem, courses={**problem.courses, 'A': replace(problem.courses['A'], min_working_days=3)})
    path = tmp_path / 'instance.ectt'
    write_ectt(problem, path)
    assert parse_ctt(path, project_to_ud2=True) == problem
    schedule = tmp_path / 'solution.out'
    schedule.write_text('A R1 0 0\nB R1 0 1\nC R2 0 0\nCost: 70\nTime: 1\n')
    assert score_assignment(problem, read_timetable(problem, schedule)) == 70
    schedule.write_text('A R1 0 0\nB R1 0 1\nC R2 -1 2\n')
    with pytest.raises(ValueError):
        read_timetable(problem, schedule)
    schedule.write_text('A R1 0 0\nB R1 0 0\nC R2 0 0\n')
    with pytest.raises(ValueError):
        read_timetable(problem, schedule)


def test_invalid_soft_solver_output_never_becomes_a_reference(tmp_path):
    binary = tmp_path / 'invalid_solver'
    binary.write_text(f'#!{sys.executable}\nimport sys\nfrom pathlib import Path\n'
                      "Path(sys.argv[sys.argv.index('--main::output_file')+1]).write_text('A R1 0 0\\n')\n")
    binary.chmod(0o755)
    config = SolverConfig(greedy_trials=2, soft_solver=str(binary), soft_seconds=1)
    with SolverPipeline(config) as pipeline:
        result = pipeline.solve_batch([{'problem': bottleneck(), 'seed': 42, 'id': 'invalid'}], tmp_path)[0]
    assert result['soft_solver']['status'] == 'INVALID_OUTPUT'
    assert result['reference_soft_objective'] == result['initial_soft_objective']
    score_assignment(bottleneck(), result['assignment'])


def test_enhancement_preserves_source_and_split_membership(tmp_path):
    source, output = tmp_path / 'original', tmp_path / 'enhanced'
    source.mkdir()
    prefix = 'cb_ctt_2021_medium'
    original_bytes = {}
    for split in ('train', 'val', 'test'):
        problem = replace(bottleneck(), name=split)
        path = source / f'{split}.ectt'
        # Enhancement consumes plain CTT just like existing generated sets.
        write_ectt(problem, path)
        text = path.read_text().replace('Min_Max_Daily_Lectures: 0 2\n', '').replace('UnavailabilityConstraints:', 'Constraints:')
        text = text.replace('RoomConstraints: 0\n', '').replace('ROOM_CONSTRAINTS:\n', '')
        for c in problem.courses.values():
            text = text.replace(f'{c.id} {c.teacher_id} 1 1 30 0', f'{c.id} {c.teacher_id} 1 1 30')
        text = text.replace('R1 10 0', 'R1 10').replace('R2 10 0', 'R2 10')
        path = source / f'{split}.ctt'
        path.write_text(text)
        assignment = solve_cp_sat(problem, 42, 5)['assignment']
        solution = source / f'{split}_solution.json'
        solution.write_text(json.dumps({'assignment': assignment}))
        row = dict(path=path.name, solution_path=solution.name, sha256=sha256(path),
                   problem_sha256=fingerprint(path), generator_parameters={'seed': 42},
                   lectures=3, courses=3, rooms=2, curricula=2, occupancy=.75, unavailability_fraction=1/6)
        (source / f'{prefix}_{split}.json').write_text(json.dumps({'seed': 2021, 'instances': [row]}))
    original_bytes = {p: p.read_bytes() for p in source.iterdir()}
    summary = enhance_curriculum(source, output, difficulty='medium', solver_config=SolverConfig(greedy_trials=4))
    assert summary['counts'] == {'train': 1, 'val': 1, 'test': 1}
    for path, content in original_bytes.items():
        assert path.read_bytes() == content
    for split in ('train', 'val', 'test'):
        row = read_archive(output / f'{prefix}_{split}.npz').manifest['instances'][0]
        assert Path(row['path']).stem == split and row['source_split_index'] == 0
        assert row['reference_soft_objective'] <= row['existing_soft_objective']
    with pytest.raises(ValueError, match='fresh output'):
        enhance_curriculum(source, output, difficulty='medium', solver_config=SolverConfig())


@pytest.mark.skipif(not Path('artifacts/cb_ctt_solver_build/cb-ctt/src/ctt.exe').exists(), reason='Build optional C++ integration first')
def test_built_solver_warm_start_and_unusual_soft_requirement(tmp_path):
    problem = replace(bottleneck(), n_days=5, periods_per_day=6,
                      courses={k: replace(c, min_working_days=3) for k, c in bottleneck().courses.items()})
    initial = solve_cp_sat(problem, 7, 5)['assignment']
    config = SolverConfig(soft_solver='artifacts/cb_ctt_solver_build/cb-ctt/src/ctt.exe', soft_seconds=1)
    assignment, report = optimize_soft(problem, initial, 7, config, tmp_path / 'run')
    assert report['warm_start'] and report['status'] == 'FINISHED'
    assert assignment is not None
    assert score_assignment(problem, assignment) >= 90
    assert report['solver_reported_soft_objective'] == score_assignment(problem, assignment)


def test_soft_timeout_keeps_a_validated_reference(tmp_path):
    binary = tmp_path / 'slow_solver'
    binary.write_text(f'#!{sys.executable}\nimport time\ntime.sleep(30)\n')
    binary.chmod(0o755)
    with SolverPipeline(SolverConfig(greedy_trials=1, soft_solver=str(binary), soft_seconds=1)) as pipeline:
        result = pipeline.solve_batch([{'problem': bottleneck(), 'seed': 42, 'id': 'slow'}], tmp_path)[0]
    assert result['soft_solver']['status'] == 'TIMEOUT'
    assert result['reference_soft_objective'] == result['initial_soft_objective']
    score_assignment(bottleneck(), result['assignment'])
