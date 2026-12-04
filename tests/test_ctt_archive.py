import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dataset.ctt_archive import read_archive, save_archive
from dataset.ctt_dataset import collate, load_examples, load_instances
from dataset.ctt_encode import encode, MAX_PERIODS_PER_DAY
from dataset.ctt_parser import parse_ctt_text
from dataset.cb_ctt_solvers import score_assignment, solve_cp_sat
from scripts.prepare_cb_ctt_publication import pack_curriculum, fingerprint, sha256

CTT = """Name: example
Courses: 2
Rooms: 2
Days: 2
Periods_per_day: 3
Curricula: 1
Constraints: 2
COURSES:
c1 teacher 2 2 15
c2 teacher 2 2 25
ROOMS:
r1 20
r2 30
CURRICULA:
q1 2 c1 c2
UNAVAILABILITY_CONSTRAINTS:
c1 0 0
c2 1 2
END.
"""


def test_self_contained_roundtrip_mixed_loading_and_limits(tmp_path):
    p = parse_ctt_text(CTT)
    ref = json.dumps(solve_cp_sat(p, 42, 5))
    archive_path = tmp_path / 'split.npz'
    manifest = {'instances': [{'id': 'first'}, {'id': 'second'}]}
    texts = [CTT, CTT.replace('example', 'second').replace('r2 30', 'r2 40')]
    save_archive(archive_path, texts, references=[ref, ref], manifest=manifest)
    archive = read_archive(archive_path)
    assert archive.texts == texts
    assert archive.references == [ref, ref]
    assert archive.manifest == manifest
    with np.load(archive_path, allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)
    records = load_instances([archive_path])
    assert [r.name for r in records] == ['example', 'second']
    for r, text in zip(records, texts):
        expected = encode(parse_ctt_text(text))
        assert r.problem == parse_ctt_text(text)
        for k, v in expected.items():
            np.testing.assert_array_equal(r.arrays[k], v)
    assert len(load_instances([archive_path], limit=1)) == 1
    assert len(load_examples([archive_path])) == 2
    raw = tmp_path / 'old.ctt'
    raw.write_text(CTT)
    old_npz = tmp_path / 'old_encoded.npz'
    np.savez(old_npz, **encode(p))
    assert len(load_instances([old_npz, archive_path, raw])) == 4
    raw.unlink()
    assert len(load_examples([old_npz])) == 1  # legacy feature-only API unchanged
    with pytest.raises(FileNotFoundError):
        load_instances([old_npz])
    with pytest.raises(FileExistsError):
        save_archive(archive_path, [CTT])
    with pytest.raises(ValueError, match='nonempty'):
        save_archive(tmp_path / 'empty.npz', [])


def test_reference_metrics_and_repair_work_without_text_files(tmp_path):
    from pretrain_ctt import solution_metrics
    from repair_ctt import decode, run_instance
    torch.set_num_threads(1)
    path = tmp_path / 'split.npz'
    save_archive(path, [CTT])
    instance = load_instances([path])[0]
    problem = instance.problem
    solution = solve_cp_sat(problem, 7, 5)['assignment']
    expected_cost = score_assignment(problem, solution)
    batch = collate([instance.arrays], np.random.default_rng(42))
    nr = batch['room_mask'].shape[1]
    indices = []
    for cid, c in problem.courses.items():
        for li in range(c.n_lectures):
            a = solution[f'{cid}#{li}']
            day, slot = divmod(a['period'], problem.periods_per_day)
            indices.append((day * MAX_PERIODS_PER_DAY + slot) * nr + list(problem.rooms).index(a['room']))
    logits = torch.full((1, len(indices), 54 * nr), -1.0)
    logits[0, torch.arange(len(indices)), indices] = 1
    metrics = solution_metrics(logits, nr, [problem])
    assert metrics['hard_violations'] == 0
    assert metrics['soft_objective'] == expected_cost
    hinted, cold = run_instance(problem, decode(np.array(indices), problem, nr), 3, 1)
    assert hinted['status'] in {'OPTIMAL', 'FEASIBLE'}
    assert cold['status'] in {'OPTIMAL', 'FEASIBLE'}


def test_migration_preserves_order_checks_hashes_and_references(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'packed'
    source.mkdir()
    for i, split in enumerate(('train', 'val', 'test')):
        # Distinct contents (not just names) prevent leakage across splits.
        text = CTT.replace('example', split).replace('r1 20', f'r1 {20+i}')
        raw = source / f'{split}.ctt'
        raw.write_text(text)
        p = parse_ctt_text(text)
        solution = solve_cp_sat(p, 42, 5)
        ref = source / f'{split}_solution.json'
        ref.write_text(json.dumps(solution))
        row = dict(path=raw.name, solution_path=ref.name, sha256=sha256(raw),
                   problem_sha256=fingerprint(raw), reference_soft_objective=solution['soft_objective'])
        (source / f'cb_ctt_2021_easy_{split}.json').write_text(json.dumps({'instances': [row]}))
    pack_curriculum(source, output, 'easy')
    for split in ('train', 'val', 'test'):
        archive = read_archive(output / f'cb_ctt_2021_easy_{split}.npz')
        assert archive.texts == [(source / f'{split}.ctt').read_text()]
        assert archive.references == [(source / f'{split}_solution.json').read_text()]
    assert len(list(output.iterdir())) == 3
    (source / 'train.ctt').write_text(CTT)
    with pytest.raises(ValueError, match='checksum'):
        pack_curriculum(source, tmp_path / 'bad', 'easy')


def test_ectt_projection_is_explicit_and_encoded_from_archive(tmp_path):
    text = CTT.replace('Constraints:', 'UnavailabilityConstraints:')
    text = text.replace('c1 teacher 2 2 15', 'c1 teacher 2 2 15 1')
    text = text.replace('c2 teacher 2 2 25', 'c2 teacher 2 2 25 0')
    text = text.replace('r1 20', 'r1 20 1').replace('r2 30', 'r2 30 2')
    with pytest.raises(ValueError, match='project_to_ud2'):
        parse_ctt_text(text)
    assert parse_ctt_text(text, project_to_ud2=True) == parse_ctt_text(CTT)
    path = tmp_path / 'extended.npz'
    save_archive(path, [text], project_to_ud2=True)
    assert load_instances([path])[0].problem == parse_ctt_text(CTT)
    with pytest.raises(ValueError, match='unavailabilityconstraints'):
        parse_ctt_text(text.replace('UnavailabilityConstraints: 2', 'UnavailabilityConstraints: 3'), project_to_ud2=True)


def test_generic_archive_cli_preserves_encoding_seed(tmp_path):
    import os
    import subprocess
    import sys
    raw = tmp_path / 'input.ctt'
    raw.write_text(CTT)
    archive = tmp_path / 'split.npz'
    subprocess.run([sys.executable, '-m', 'dataset.ctt_encode', str(raw), '--archive', str(archive), '--seed', '17'],
                   check=True, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'})
    raw.unlink()
    record = load_instances([archive])[0]
    for key, array in encode(record.problem, seed=17).items():
        np.testing.assert_array_equal(record.arrays[key], array)


def test_malformed_and_unsupported_archives_fail_clearly(tmp_path):
    path = tmp_path / 'archive.npz'
    save_archive(path, [CTT])
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    fields['format_version'] = np.asarray(999)
    np.savez(path, **fields)
    with pytest.raises(ValueError, match='format/version'):
        load_instances([path])
    fields['format_version'] = np.asarray(1)
    fields['ctt_offsets'] = np.array([0, 100000], dtype=np.int64)
    np.savez(path, **fields)
    with pytest.raises(ValueError, match='offsets'):
        read_archive(path)
