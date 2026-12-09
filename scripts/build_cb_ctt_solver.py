#!/usr/bin/env python3
"""Build pinned iolab-uniud/cb-ctt + EasyLocal with a small UD2 pipeline patch.

Requires git, make, g++, Boost.Program_options headers and library. Downloads
stay in artifacts; upstream licenses are retained in their checkouts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

SOLVER_COMMIT = '9cb3eb63040241fd1954ba49abcaba64461702f6'
EASYLOCAL_COMMIT = 'cc951564bb53074923fa6620fa9860153de465ff'


def checkout(url, path, commit):
    if not path.exists():
        subprocess.run(['git', 'clone', '--no-checkout', url, str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', commit], check=True)
    actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != commit:
        raise ValueError(f'{path} is at {actual}, expected {commit}; use a fresh build directory')


def patch_once(path, old, new, count):
    text = path.read_text()
    if text.count(new) == count:
        return
    if text.count(old) != count:
        raise ValueError(f'Unexpected upstream source: {path}')
    path.write_text(text.replace(old, new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=Path('artifacts/cb_ctt_solver_build'))
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    root = args.build_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    solver, easy = root / 'cb-ctt', root / 'easylocal-3'
    checkout('https://github.com/iolab-uniud/cb-ctt.git', solver, SOLVER_COMMIT)
    checkout('https://bitbucket.org/satt/easylocal-3.git', easy, EASYLOCAL_COMMIT)
    # Accept an independently validated witness in both noninteractive methods.
    patch_once(solver / 'src/CTT_Main.cc',
               '      InitialSolution(tt_solver, tt_solverH, result_s1, time);',
               '''      // Pipeline patch v1: start from an existing feasible timetable.
      if (init_state.IsSet())
      {
        ifstream initial_file{string(init_state)};
        if (!initial_file) throw runtime_error("Cannot open initial timetable");
        initial_file >> result_s1.output;
        if (!initial_file) throw runtime_error("Incomplete initial timetable");
        result_s1.cost = tt_sm.CostFunctionComponents(result_s1.output);
        if (result_s1.cost.violations != 0)
          throw runtime_error("Initial timetable violates hard constraints");
      }
      else
        InitialSolution(tt_solver, tt_solverH, result_s1, time);''', 2)
    # Keep even unusual valid UD2 soft requirements unchanged by the adapter.
    patch_once(solver / 'src/CTT_Data.cc',
               '  if (c.min_working_days > c.lectures)\n    c.min_working_days = c.lectures;',
               '  // Pipeline patch v1: preserve the input minimum-working-days soft requirement.', 1)
    # Room capacity is soft in UD2: lack of a sufficiently large room is valid.
    patch_once(solver / 'src/CTT_Data.cc',
               '    if (adequate_rooms[c].size() == 0)\n      throw invalid_argument("Course " + to_string(c) + " has no adequate rooms");',
               '''    // Pipeline patch v1: permit capacity penalties when every room is too small.
    if (adequate_rooms[c].empty())
    {
      adequate_rooms[c].resize(rooms);
      iota(adequate_rooms[c].begin(), adequate_rooms[c].end(), 0);
    }''', 1)
    subprocess.run(['make', '-C', str(solver / 'src'), f'-j{args.jobs}', f'EASYLOCAL={easy}'], check=True)
    binary = solver / 'src/ctt.exe'
    manifest = {'solver_url': 'https://github.com/iolab-uniud/cb-ctt', 'solver_commit': SOLVER_COMMIT,
                'easylocal_commit': EASYLOCAL_COMMIT, 'pipeline_patch_version': 1,
                'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'patched_source_sha256': {name: hashlib.sha256((solver / 'src' / name).read_bytes()).hexdigest()
                                          for name in ('CTT_Main.cc', 'CTT_Data.cc')}}
    binary.with_suffix('.exe.build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(binary)


if __name__ == '__main__':
    main()
