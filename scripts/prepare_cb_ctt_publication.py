#!/usr/bin/env python3
"""Import De Coster et al.'s instances and generate easy or medium curricula.

The published corpus stays in ECTT form (no reference schedules are supplied).
The generated sets use the archived generator with explicit size restrictions,
not the publication's PCA parameter sampling or its full difficulty distribution.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
import random
import tarfile
import urllib.request
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

# Also support `python scripts/prepare_cb_ctt_publication.py` from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dataset.ctt_parser import CTTProblem, parse_ctt, parse_ctt_text
from dataset.ctt_archive import CTTArchive, read_archive, save_archive
from dataset.ctt_encode import encode
from dataset.ctt_solver import evaluate_assignment

from dataset.cb_ctt_solvers import SolverConfig, SolverPipeline, score_assignment

DOI = "https://doi.org/10.1007/s10951-021-00701-x"
SOURCE_URL = "https://cdlab-artis.dbai.tuwien.ac.at/papers/cb-ctt/cb_ctt_instance_space_analysis.tar.gz"
ARCHIVE_SHA256 = "75d4228d9b674332d8a601ade9d80183740621e8162069cc19273c08dc749a96"
GENERATOR_SHA256 = "c2a0c2397418999f687a4d75783ba1b501f33100ac01ed79a5d73f39a7d0b142"
GENERATOR_PATH = "random_generator/udine_real/gen/random_generator.py"
PROFILES_PATH = "random_generator/udine_real/used_instances.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def extract_source(archive: Path, destination: Path) -> None:
    """Extract only data and the two reviewed generator inputs, never tar paths."""
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive checksum differs from the reviewed publication archive")
    exact = {"README.md", GENERATOR_PATH, PROFILES_PATH}
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            relative = Path(member.name).relative_to("upload_archive")
            if ".." in relative.parts or relative.is_absolute():
                raise ValueError(f"Unsafe archive member: {member.name}")
            if not member.isfile():
                continue
            if relative.as_posix() not in exact and not (
                relative.parts[:2] in {("instances", "random"), ("instances", "real")}
                and relative.suffix == ".ectt"
            ):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raise ValueError(f"Refusing to overwrite symlink {target}")
            stream = bundle.extractfile(member)
            assert stream is not None
            target.write_bytes(stream.read())


def fingerprint(path: Path) -> str:
    # Ignore name and insignificant whitespace; group exact problem duplicates.
    lines = [" ".join(line.split()) for line in path.read_text().splitlines()
             if line.strip() and not line.startswith("Name:")]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def partition(records: list[dict], seed: int) -> dict[str, list[dict]]:
    """Keep duplicate problem contents together across the 80/10/10 holdouts."""
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(record["problem_sha256"], []).append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    cuts = (int(.8 * n), int(.9 * n))
    return {
        "train": [r for key in keys[:cuts[0]] for r in groups[key]],
        "val": [r for key in keys[cuts[0]:cuts[1]] for r in groups[key]],
        "test": [r for key in keys[cuts[1]:] for r in groups[key]],
    }


def features(problem: CTTProblem) -> dict:
    return {
        "lectures": sum(c.n_lectures for c in problem.courses.values()), "courses": len(problem.courses),
        "rooms": len(problem.rooms), "curricula": len(problem.curricula),
        "days": problem.n_days, "periods_per_day": problem.periods_per_day,
        "occupancy": sum(c.n_lectures for c in problem.courses.values()) / (problem.n_periods * len(problem.rooms)),
        "unavailability_fraction": len(problem.unavailability) / (len(problem.courses) * problem.n_periods),
    }


def summarize(records: list[dict]) -> dict:
    return {key: {"min": min(r[key] for r in records),
                  "median": float(np.median([r[key] for r in records])),
                  "max": max(r[key] for r in records)}
            for key in ("lectures", "courses", "rooms", "curricula", "occupancy", "unavailability_fraction")}


def import_corpus(source: Path, output: Path, seed: int) -> dict:
    paths = sorted((source / "instances/random").glob("*.ectt"))
    if len(paths) != 7001:
        raise ValueError(f"Expected 7001 published synthetic instances, found {len(paths)}")
    records = []
    for path in paths:
        problem = parse_ctt(path, project_to_ud2=True)
        records.append({"path": path.relative_to(output).as_posix(),
                        "sha256": sha256(path), "problem_sha256": fingerprint(path),
                        "name": problem.name, **features(problem)})
    splits = partition(records, seed)
    for split, rows in splits.items():
        save_archive(output / f"cb_ctt_2021_{split}.npz",
                     [(output / row["path"]).read_text() for row in rows], project_to_ud2=True,
                     manifest={"doi": DOI, "seed": seed, "split": split,
                               "format": "original ECTT; explicit UD2 projection; no reference schedules",
                               "instances": rows})
    return {"counts": {s: len(r) for s, r in splits.items()},
            "unique_problems": len({r["problem_sha256"] for r in records}),
            "statistics": summarize(records)}


def load_generator(path: Path):
    """Apply only Python 2 -> 3 compatibility fixes to the pinned upstream code."""
    if sha256(path) != GENERATOR_SHA256:
        raise ValueError("Unexpected generator version")
    code = path.read_text()
    replacements = {
        "self.opts.min_courses_per_teacher * range(self.opts.teachers)":
            "self.opts.min_courses_per_teacher * list(range(self.opts.teachers))",
        "courses = sorted(list(courses))":
            'courses = sorted(courses, key=lambda c: c["id"])',
        'string.join([c["id"] for c in courses], " ")':
            '" ".join(c["id"] for c in courses)',
        "for course, day, period in unavail:":
            "for course, day, period in sorted(unavail):",
    }
    for old, new in replacements.items():
        if code.count(old) != 1:
            raise ValueError(f"Generator compatibility patch no longer applies: {old}")
        code = code.replace(old, new)
    namespace = {"__name__": "publication_generator"}
    exec(compile(code, str(path), "exec"), namespace)
    return namespace["TimetablingInstance"]


def easy_parameters(rng: random.Random, profile: dict, name: str, seed: int):
    """Bootstrap a real profile, then explicitly restrict size and pressure."""
    value = lambda key: float(profile[key])
    n_courses = rng.randint(6, 12)
    periods = int(value("periods"))  # filtered to real five-day, 5/6-period weeks
    avg_lectures = min(3., max(2., value("avg_lects_per_course")))
    lectures = round(n_courses * avg_lectures)
    rooms = max(2, min(4, math.ceil(lectures / (25 * rng.uniform(.30, .50)))))
    teachers = max(math.ceil(n_courses / 2), min(n_courses - 1,
                   round(n_courses * value("teachers") / value("courses"))))
    curricula = max(3, min(8, round(n_courses * value("n_curricula") / value("courses"))))
    unavailability = min(.10, max(.03, value("constraints") /
                         (value("courses") * value("days") * periods)))
    return SimpleNamespace(
        name=name, seed=seed, out="", gen_ctt=True,
        n_courses=n_courses, lectures=lectures, n_rooms=rooms,
        days=5, periods_per_day=periods,
        min_lects_per_course=2, max_lects_per_course=min(4, max(2, int(value("max_lects_per_course")))),
        teachers=teachers, min_courses_per_teacher=1, max_courses_per_teacher=2,
        curricula=curricula, min_courses_per_curriculum=2, max_courses_per_curriculum=4,
        min_room_size=max(10, int(value("min_room_size"))),
        max_room_size=max(int(value("min_room_size")) + 20, int(value("max_room_size"))),
        constraints=round(n_courses * 5 * periods * unavailability),
    )


def medium_parameters(rng: random.Random, profile: dict, name: str, seed: int):
    """Increase size and constraint pressure while retaining upstream mechanisms."""
    value = lambda key: float(profile[key])
    n_courses = rng.randint(20, 32)
    periods = int(value("periods"))
    # The easy real profiles have few lectures per course. Explicitly raise
    # this range for the medium adaptation; these are not fitted PCA samples.
    lectures = round(n_courses * rng.uniform(3.2, 3.8))
    rooms = max(3, min(7, round(lectures / (5 * periods * rng.uniform(.58, .72)))))
    teachers = max(math.ceil(n_courses / 3), min(n_courses - 1,
                   round(n_courses * min(.60, max(.40, value("teachers") / value("courses"))))))
    curricula = max(8, min(16, round(n_courses * rng.uniform(.40, .55))))
    return SimpleNamespace(
        name=name, seed=seed, out="", gen_ctt=True,
        n_courses=n_courses, lectures=lectures, n_rooms=rooms,
        days=5, periods_per_day=periods,
        min_lects_per_course=3, max_lects_per_course=5,
        teachers=teachers, min_courses_per_teacher=1, max_courses_per_teacher=3,
        curricula=curricula, min_courses_per_curriculum=3, max_courses_per_curriculum=5,
        min_room_size=max(10, int(value("min_room_size"))),
        max_room_size=max(int(value("min_room_size")) + 20, int(value("max_room_size"))),
        constraints=round(n_courses * 5 * periods * rng.uniform(.12, .22)),
    )


def in_curriculum_range(problem: CTTProblem, stats: dict, difficulty: str) -> bool:
    if difficulty == "easy":
        return 12 <= sum(c.n_lectures for c in problem.courses.values()) <= 36 and stats["occupancy"] <= .5
    if difficulty == "medium":
        return 60 <= sum(c.n_lectures for c in problem.courses.values()) <= 112 and .50 <= stats["occupancy"] <= .75
    raise ValueError(f"Unknown difficulty: {difficulty}")



def load_real_profiles(source: Path) -> list[dict]:
    # The supplied parameter table also contains synthetic observations. Only
    # bootstrap profiles from the archive's explicitly real-world collection.
    bundled = source / "eligible_profiles.json"
    if bundled.exists():
        return json.loads(bundled.read_text())
    real_names = {
        line.split(":", 1)[1].strip()
        for path in (source / "instances/real").glob("*.ectt")
        for line in path.read_text(encoding="latin-1").splitlines()[:1]
        if line.startswith("Name:")
    }
    with (source / PROFILES_PATH).open() as stream:
        profiles = {r["name"]: r for r in csv.DictReader(stream)
                    if r["name"] in real_names
                    and float(r["days"]) == 5 and float(r["periods"]) in (5, 6)}
    profiles = [profiles[k] for k in sorted(profiles)]
    if not profiles:
        raise ValueError("No eligible empirical parameter profiles")
    return profiles


def validate_references(texts, references, rows):
    """Check every witness against both the strict adapter and native evaluator."""
    costs = []
    for text, reference, row in zip(texts, references, rows, strict=True):
        problem = parse_ctt_text(text)
        encode(problem)  # Fail on model-incompatible dimensions before exporting.
        assignment = json.loads(reference)["assignment"]
        cost = score_assignment(problem, assignment)
        lectures = [(cid, i) for cid, c in problem.courses.items() for i in range(c.n_lectures)]
        metrics = evaluate_assignment(problem,
            {lec: assignment[f"{lec[0]}#{lec[1]}"]["period"] for lec in lectures},
            {lec: assignment[f"{lec[0]}#{lec[1]}"]["room"] for lec in lectures})
        if metrics["hard_violations"] or metrics["soft_objective"] != cost:
            raise ValueError(f"Reference disagrees with native evaluator: {problem.name}")
        if row.get("reference_soft_objective", cost) != cost:
            raise ValueError(f"Reference disagrees with manifest: {problem.name}")
        costs.append(cost)
    return costs


def read_source_split(source, prefix, split):
    """Read our archive or the sibling repository's legacy manifest/raw files."""
    source = Path(source)
    path = source / f"{prefix}_{split}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            packed = "archive_format" in data
        if packed:
            archive = read_archive(path)
            for text, row in zip(archive.texts, archive.manifest["instances"], strict=True):
                if hashlib.sha256(text.encode("utf-8")).hexdigest() != row["sha256"]:
                    raise ValueError(f"Archived instance checksum mismatch: {row['path']}")
            return archive
    manifest_path = source / f"{prefix}_{split}.json"
    manifest = json.loads(manifest_path.read_text())
    texts, references = [], []
    for row in manifest["instances"]:
        raw = source / row["path"]
        if sha256(raw) != row["sha256"]:
            raise ValueError(f"Source instance checksum mismatch: {raw}")
        texts.append(raw.read_bytes().decode("utf-8"))
        references.append((source / row["solution_path"]).read_bytes().decode("utf-8"))
    manifest = {**manifest, "doi": DOI, "source_manifest_sha256": sha256(manifest_path)}
    summary_path = source / f"{prefix}_summary.json"
    if not summary_path.exists():
        summary_path = source / "cb_ctt_2021_summary.json"
    if summary_path.exists():
        manifest["source_summary"] = json.loads(summary_path.read_text())
    return CTTArchive(texts, references, manifest)


def pack_curriculum(source, output, difficulty):
    """Losslessly migrate all three splits without regenerating or re-solving."""
    prefix = f"cb_ctt_2021_{difficulty}"
    if any((output / f"{prefix}_{s}.npz").exists() for s in ("train", "val", "test")):
        raise ValueError("Destination already contains split archives; use a fresh output")
    seen = set()
    for split in ("train", "val", "test"):
        archive = read_source_split(source, prefix, split)
        rows = archive.manifest["instances"]
        digests = {r["problem_sha256"] for r in rows}
        if seen & digests:
            raise ValueError("Duplicate problems leak across splits")
        seen.update(digests)
        validate_references(archive.texts, archive.references, rows)
        save_archive(output / f"{prefix}_{split}.npz", archive.texts,
                     references=archive.references, manifest=archive.manifest,
                     encoding_seed=archive.encoding_seed, project_to_ud2=archive.project_to_ud2)
        print(f"packed {prefix}_{split}: {len(rows)} validated instances", flush=True)


def export_curriculum(output, prefix, seed, difficulty, splits, config, candidates, rejections):
    """Export only into a fresh namespace; preserve supplied split ordering."""
    records = [r for rows in splits.values() for r in rows]
    problems = [parse_ctt(output / r["path"]) for r in records]
    dimensions = [max(sum(c.n_lectures for c in p.courses.values()) for p in problems),
                  max(p.n_periods for p in problems), max(len(p.rooms) for p in problems),
                  max(len(p.curricula) for p in problems)]
    all_soft = []
    for split, rows in splits.items():
        manifest = {
            "doi": DOI, "seed": seed, "split": split, "dimensions": dimensions, "difficulty": difficulty,
            "solver_config": asdict(config),
            "reference_kind": "hard-feasible; best validated reference, not necessarily soft-optimal",
            "instances": rows}
        texts = [(output / row["path"]).read_text() for row in rows]
        references = [(output / row["solution_path"]).read_text() for row in rows]
        all_soft.extend(validate_references(texts, references, rows))
        save_archive(output / f"{prefix}_{split}.npz", texts, references=references, manifest=manifest)
    greedy_failed = [r for r in records if r["greedy"]["successes"] == 0]
    failed_cp = sum(n for reason, n in rejections.items() if reason.startswith("cp_sat_"))
    eligible = len(records) + failed_cp
    greedy_failures = len(greedy_failed) + failed_cp
    return {"counts": {s: len(rows) for s, rows in splits.items()}, "dimensions": dimensions,
            "candidates": candidates, "difficulty": difficulty, "rejections": dict(rejections),
            "solver_config": asdict(config), "statistics": summarize(records),
            "hard_feasible_references": len(records),
            "feasibility_audit": {"eligible_candidates": eligible, "greedy_failures": greedy_failures,
                                  "greedy_failure_rate": greedy_failures / eligible,
                                  "cp_sat_infeasible": rejections.get("cp_sat_infeasible", 0),
                                  "cp_sat_unknown": rejections.get("cp_sat_unknown", 0)
                                      + sum(r.get("cp_sat", {}).get("status") == "UNKNOWN" for r in records)},
            "cp_sat_rescued": sum(r.get("cp_sat", {}).get("status") in ("FEASIBLE", "OPTIMAL") for r in greedy_failed),
            "greedy_success_rate": {"min": min(r["greedy"]["success_rate"] for r in records),
                                    "mean": float(np.mean([r["greedy"]["success_rate"] for r in records])),
                                    "max": max(r["greedy"]["success_rate"] for r in records)},
            "reference_soft_objective": {"min": min(all_soft), "mean": float(np.mean(all_soft)), "max": max(all_soft)},
            "soft_solver_statuses": dict(Counter(r.get("soft_solver", {}).get("status", "SKIPPED") for r in records)),
            "soft_solver_improved": sum(r["reference_soft_objective"] < r["initial_soft_objective"] for r in records)}


def save_reference(output, path, result):
    assignment = result.pop("assignment")
    solution = path.with_name(path.stem + "_solution.json")
    write_json(solution, {"assignment": assignment, "reference_kind": "hard-feasible, not necessarily optimal", **result})
    return solution.relative_to(output).as_posix()


def generate_curriculum(source: Path, output: Path, seed: int, counts: dict[str, int], *,
                        difficulty: str, solver_config: SolverConfig | None = None) -> dict:
    if difficulty not in {"easy", "medium"}:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    if set(counts) != {"train", "val", "test"} or any(n < 1 for n in counts.values()):
        raise ValueError("Positive train, val and test counts are required")
    prefix = f"cb_ctt_2021_{difficulty}"
    if any(output.glob(f"{prefix}_*")):
        raise ValueError(f"Output already contains {prefix} artifacts")
    config = solver_config or SolverConfig(soft_solver=str(Path("artifacts/cb_ctt_solver_build/cb-ctt/src/ctt.exe").resolve()))
    config.validate()
    generator = load_generator(source / GENERATOR_PATH)
    profiles = load_real_profiles(source)
    parameters_fn = easy_parameters if difficulty == "easy" else medium_parameters
    rng = random.Random(seed)
    records, seen = [], set()
    total, candidates = sum(counts.values()), 0
    raw = output / f"{prefix}_raw"
    raw.mkdir(parents=True, exist_ok=True)
    rejections = Counter()
    with SolverPipeline(config) as pipeline, (output / f"{prefix}_candidates.jsonl").open("x") as audit:
        def log(row):
            audit.write(json.dumps(row, sort_keys=True) + "\n")
            audit.flush()
        while len(records) < total:
            items, rows = [], []
            # Fixed batch size, independent of concurrency, keeps generation reproducible.
            while len(items) < min(32, total - len(records)):
                candidates += 1
                if candidates > total * 100:
                    raise RuntimeError(f"Too many rejected candidates: {rejections}")
                name = f"cb_ctt_{difficulty}_candidate_{candidates:06d}"
                instance_seed = rng.randrange(1, 2**31)
                profile = rng.choice(profiles)
                opts = parameters_fn(rng, profile, name, instance_seed)
                path = raw / f"{name}.ctt"
                path.write_text("".join(generator(opts).genInstanceDef()))
                problem = parse_ctt(path)
                stats, digest = features(problem), fingerprint(path)
                row = {"candidate_id": candidates, "path": path.relative_to(output).as_posix(),
                       "sha256": sha256(path), "problem_sha256": digest,
                       "profile": profile["name"], "generator_parameters": vars(opts).copy(), **stats}
                reason = None
                if not in_curriculum_range(problem, stats, difficulty):
                    reason = "size_or_occupancy"
                elif digest in seen:
                    reason = "duplicate"
                if reason:
                    rejections[reason] += 1
                    path.unlink()
                    log({**row, "path": None, "status": "FILTERED", "reason": reason})
                    continue
                seen.add(digest)
                items.append({"problem": problem, "seed": instance_seed, "id": name})
                rows.append(row)
            results = pipeline.solve_batch(items, output / f"{prefix}_solver_runs")
            for row, result in zip(rows, results, strict=True):
                if result["assignment"] is None:
                    rejections["cp_sat_" + result["status"].lower()] += 1
                    result.pop("assignment")
                    log({**row, **result})  # retain raw UNKNOWN/INFEASIBLE instances for later analysis
                    continue
                row["accepted_id"] = len(records)
                row["solution_path"] = save_reference(output, output / row["path"], result)
                row.update(result)
                records.append(row)
                log(row)
            print(f"generated {len(records)}/{total} {difficulty} instances ({candidates} candidates)", flush=True)
    order = np.random.default_rng(seed).permutation(total)
    splits, offset = {}, 0
    for split, count in counts.items():
        splits[split] = [records[i] for i in order[offset:offset+count]]
        offset += count
    return export_curriculum(output, prefix, seed, difficulty, splits, config, candidates, rejections)


def enhance_curriculum(source: Path, output: Path, *, difficulty: str, solver_config: SolverConfig) -> dict:
    """Write new references/arrays alongside immutable copies of existing problems."""
    prefix = f"cb_ctt_2021_{difficulty}"
    if source.resolve() == output.resolve() or any(output.glob(f"{prefix}_*")):
        raise ValueError("Enhancement requires a fresh output directory; existing datasets are never overwritten")
    solver_config.validate()
    archives = {s: read_source_split(source, prefix, s) for s in ("train", "val", "test")}
    manifests = {s: a.manifest for s, a in archives.items()}
    output.mkdir(parents=True, exist_ok=True)
    raw = output / f"{prefix}_raw"
    raw.mkdir()
    splits = {s: [] for s in manifests}
    originals = [(s, row, text, ref) for s, a in archives.items()
                 for row, text, ref in zip(a.manifest["instances"], a.texts, a.references, strict=True)]
    with SolverPipeline(solver_config) as pipeline:
        for offset in range(0, len(originals), 32):
            batch, items, rows = originals[offset:offset+32], [], []
            for index, (split, old, text, reference) in enumerate(batch, start=offset):
                path = raw / Path(old["path"]).name
                if path.exists():
                    raise ValueError(f"Repeated instance filename: {path.name}")
                path.write_text(text)
                assignment = json.loads(reference)["assignment"]
                original_solution = path.with_name(path.stem + "_original_solution.json")
                original_solution.write_text(reference)
                row = {k: v for k, v in old.items() if k not in
                       {"greedy_attempts", "greedy", "cp_sat", "soft_solver", "feasibility_source", "status"}}
                row.update(path=path.relative_to(output).as_posix(),
                           original_solution_path=original_solution.relative_to(output).as_posix(),
                           source_archive=str((source / f"{prefix}_{split}.npz").resolve()),
                           source_split_index=len(splits[split]) + sum(item[0] == split for item in batch[:index-offset]))
                items.append({"problem": parse_ctt(path), "seed": old["generator_parameters"]["seed"],
                              "id": path.stem, "assignment": assignment})
                rows.append(row)
            results = pipeline.solve_batch(items, output / f"{prefix}_solver_runs")
            for (split, *_), row, result in zip(batch, rows, results, strict=True):
                if result["assignment"] is None:
                    raise ValueError("Validated existing reference was lost")
                row["solution_path"] = save_reference(output, output / row["path"], result)
                row.update(result)
                splits[split].append(row)
            print(f"enhanced {offset + len(batch)}/{len(originals)} instances", flush=True)
    return export_curriculum(output, prefix, manifests["train"]["seed"], difficulty, splits,
                             solver_config, len(originals), {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-from", type=Path, help="Pack existing split manifests and raw references, preserving order")
    parser.add_argument("--archive", type=Path, help="Existing archive; otherwise download it")
    parser.add_argument("--source-dir", type=Path,
                        help="Reuse extracted publication source; generate only the selected curriculum")
    parser.add_argument("--difficulty", choices=("easy", "medium"), default="easy")
    parser.add_argument("--output-dir", type=Path, default=Path("data/CB_CTT_2021"))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--easy-train", type=int, default=5000)
    parser.add_argument("--easy-val", type=int, default=500)
    parser.add_argument("--easy-test", type=int, default=500)
    parser.add_argument("--medium-train", type=int, default=5000)
    parser.add_argument("--medium-val", type=int, default=500)
    parser.add_argument("--medium-test", type=int, default=500)
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--enhance-from", type=Path, help="Existing curriculum directory; preserve its splits in a fresh output")
    parser.add_argument("--greedy-trials", type=int, default=20, help="Fixed number of independent trials per instance (no early stop)")
    parser.add_argument("--greedy-workers", type=int, default=1, help="Parallel greedy trial processes")
    parser.add_argument("--cp-sat-workers", type=int, default=1, help="Parallel instances; each CP-SAT process uses one search worker")
    parser.add_argument("--cp-sat-seconds", type=float, default=30)
    parser.add_argument("--soft-solver", type=Path, default=Path("artifacts/cb_ctt_solver_build/cb-ctt/src/ctt.exe"))
    parser.add_argument("--soft-seconds", type=int, default=10, help="Soft optimization seconds per instance, plus 2s process grace")
    parser.add_argument("--skip-soft-optimization", action="store_true", help="Explicit feasibility-only generation/audit")
    args = parser.parse_args()
    counts = {split: getattr(args, f"{args.difficulty}_{split}") for split in ("train", "val", "test")}
    if any(n < 1 for n in counts.values()):
        parser.error("all split sizes must be positive")
    if args.source_dir and (args.archive or args.archive_only):
        parser.error("--source-dir cannot be combined with --archive or --archive-only")
    if args.pack_from:
        if args.enhance_from or args.source_dir or args.archive or args.archive_only:
            parser.error("--pack-from cannot be combined with generation/import options")
        pack_curriculum(args.pack_from, args.output_dir, args.difficulty)
        return
    if not (args.source_dir or args.archive or args.archive_only or args.enhance_from):
        args.source_dir = Path(__file__).resolve().parents[1] / "dataset/publication_source"
    config = SolverConfig(args.greedy_trials, args.greedy_workers, args.cp_sat_workers,
                          args.cp_sat_seconds, None if args.skip_soft_optimization else str(args.soft_solver.resolve()),
                          args.soft_seconds)
    if not args.archive_only:
        config.validate()
    output = args.output_dir
    if args.enhance_from:
        if args.source_dir or args.archive or args.archive_only:
            parser.error("--enhance-from cannot be combined with source/import options")
        summary = enhance_curriculum(args.enhance_from, output, difficulty=args.difficulty, solver_config=config)
        write_json(output / f"cb_ctt_2021_{args.difficulty}_summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    if args.source_dir:
        summary = {"doi": DOI, "source_url": SOURCE_URL,
                   "generator_sha256": GENERATOR_SHA256,
                   "profiles_sha256": sha256(args.source_dir / ("eligible_profiles.json" if (args.source_dir / "eligible_profiles.json").exists() else PROFILES_PATH)), "seed": args.seed,
                   args.difficulty: generate_curriculum(args.source_dir, output, args.seed, counts,
                                                        difficulty=args.difficulty, solver_config=config)}
        write_json(output / f"cb_ctt_2021_{args.difficulty}_summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return
    if any(output.glob("cb_ctt_2021*")):
        parser.error("Output already contains cb_ctt_2021 artifacts; use a fresh directory")
    archive = args.archive or output / "cb_ctt_instance_space_analysis.tar.gz"
    if not archive.exists():
        if args.archive:
            parser.error(f"Archive does not exist: {archive}")
        partial = archive.with_suffix(".download")
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, partial.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        if sha256(partial) != ARCHIVE_SHA256:
            raise ValueError("Downloaded archive checksum mismatch")
        partial.rename(archive)
    source = output / "cb_ctt_2021_source"
    extract_source(archive, source)
    summary = {"doi": DOI, "source_url": SOURCE_URL, "archive_sha256": ARCHIVE_SHA256,
               "generator_sha256": GENERATOR_SHA256, "seed": args.seed,
               "published": import_corpus(source, output, args.seed)}
    print("Imported all 7001 published instances", flush=True)
    if not args.archive_only:
        summary[args.difficulty] = generate_curriculum(source, output, args.seed, counts,
                                                      difficulty=args.difficulty, solver_config=config)
    write_json(output / "cb_ctt_2021_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
