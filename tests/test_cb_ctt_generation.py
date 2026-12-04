import json
from pathlib import Path
import random

import pytest

from dataset.ctt_archive import read_archive
from dataset.ctt_dataset import load_instances
from dataset.cb_ctt_solvers import SolverConfig
from scripts.prepare_cb_ctt_publication import (
    GENERATOR_PATH, GENERATOR_SHA256, PROFILES_PATH, easy_parameters,
    enhance_curriculum, generate_curriculum, load_real_profiles,
    medium_parameters, partition, sha256,
)

SOURCE = Path(__file__).resolve().parents[1] / 'dataset/publication_source'


def test_duplicate_groups_stay_in_one_split():
    rows = [{'id': i, 'problem_sha256': str(i // 2)} for i in range(40)]
    splits = partition(rows, 2021)
    assert splits == partition(rows, 2021)
    assert sum(map(len, splits.values())) == 40
    groups = [{r['problem_sha256'] for r in rows} for rows in splits.values()]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))


def test_bundled_generator_and_real_profiles():
    assert sha256(SOURCE / GENERATOR_PATH) == GENERATOR_SHA256
    profiles = load_real_profiles(SOURCE)
    assert [r['name'] for r in profiles] == ['EasyAcademy11', 'Fis0506-1']
    for seed in range(20):
        easy = easy_parameters(random.Random(seed), profiles[0], 'easy', seed+1)
        medium = medium_parameters(random.Random(seed), profiles[0], 'medium', seed+1)
        assert medium.n_courses > easy.n_courses
        assert medium.lectures > easy.lectures
        assert medium.constraints / medium.n_courses > easy.constraints / easy.n_courses
        assert medium.teachers <= medium.n_courses <= medium.teachers * medium.max_courses_per_teacher


def test_full_source_filters_synthetic_profiles(tmp_path):
    real = tmp_path / 'instances/real'
    real.mkdir(parents=True)
    (real / 'real.ectt').write_text('Name: real\n')
    table = tmp_path / PROFILES_PATH
    table.parent.mkdir(parents=True)
    table.write_text('name,days,periods\nreal,5,6\nsynthetic,5,6\n')
    assert load_real_profiles(tmp_path) == [{'name': 'real', 'days': '5', 'periods': '6'}]


@pytest.mark.parametrize('difficulty', ['easy', 'medium'])
def test_generate_load_and_enhance_packed_splits(tmp_path, difficulty):
    output = tmp_path / 'generated'
    summary = generate_curriculum(SOURCE, output, 2021, {'train': 2, 'val': 1, 'test': 1},
                                  difficulty=difficulty, solver_config=SolverConfig(greedy_trials=2))
    assert summary['counts'] == {'train': 2, 'val': 1, 'test': 1}
    # Move only NPZs to demonstrate that enhancement needs no loose raw files.
    portable = tmp_path / 'portable'
    portable.mkdir()
    prefix = f'cb_ctt_2021_{difficulty}'
    for path in output.glob('*.npz'):
        (portable / path.name).write_bytes(path.read_bytes())
    before = {p.name: p.read_bytes() for p in portable.iterdir()}
    enhanced = tmp_path / 'enhanced'
    enhance_curriculum(portable, enhanced, difficulty=difficulty, solver_config=SolverConfig(greedy_trials=3))
    for split, count in summary['counts'].items():
        name = f'{prefix}_{split}.npz'
        a, b = read_archive(portable / name), read_archive(enhanced / name)
        assert a.texts == b.texts
        assert len(load_instances([enhanced / name])) == count
        for old, new in zip(a.manifest['instances'], b.manifest['instances']):
            assert old['sha256'] == new['sha256']
            assert new['reference_soft_objective'] <= old['reference_soft_objective']
        assert (portable / name).read_bytes() == before[name]
    with pytest.raises(ValueError, match='already contains'):
        generate_curriculum(SOURCE, output, 2021, {'train': 1, 'val': 1, 'test': 1}, difficulty=difficulty)
