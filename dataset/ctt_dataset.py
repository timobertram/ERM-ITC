import glob
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from dataset.ctt_archive import read_archive
from dataset.ctt_encode import encode
from dataset.ctt_parser import CTTProblem, parse_ctt, parse_ctt_text

TAG_DIM = 8


def expand_paths(patterns: List[str]) -> List[str]:
    """Sorted glob matches; errors on an empty pattern."""
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"no files matched {pattern!r}")
        paths += matches
    return paths


def _pad_stack(arrays: List[np.ndarray]) -> np.ndarray:
    """Zero-pad arrays to a common shape and stack."""
    shape = np.max([a.shape for a in arrays], axis=0)
    out = np.zeros((len(arrays), *shape), dtype=arrays[0].dtype)
    for i, a in enumerate(arrays):
        out[(i, *map(slice, a.shape))] = a
    return out


def _length_mask(lengths: List[int]) -> np.ndarray:
    """Bool mask of valid positions per row."""
    return np.arange(max(lengths))[None, :] < np.array(lengths)[:, None]


@dataclass
class CTTInstance:
    arrays: Dict[str, np.ndarray]
    problem: CTTProblem | None
    name: str


def _iter_instances(paths, require_problems):
    for path in map(Path, paths):
        if path.suffix == ".ctt":
            problem = parse_ctt(path)
            yield CTTInstance(encode(problem), problem, problem.name)
            continue
        with np.load(path, allow_pickle=False) as data:
            is_archive = "archive_format" in data
            arrays = None if is_archive else dict(data)
        if is_archive:
            archive = read_archive(path, include_references=False)
            for text in archive.texts:
                problem = parse_ctt_text(text, project_to_ud2=archive.project_to_ud2)
                yield CTTInstance(encode(problem, archive.encoding_seed), problem, problem.name)
        else:
            if "lecture_features" not in arrays or "period_mask" not in arrays:
                raise ValueError(f"{path}: expected an ERM-ITC encoded instance or CTT split archive")
            raw_path = path.with_name(path.stem.removesuffix("_encoded") + ".ctt")
            problem = parse_ctt(raw_path) if require_problems else None
            yield CTTInstance(arrays, problem, problem.name if problem else path.stem)


def load_instances(paths, *, limit=None, require_problems=True):
    """Load mixed split archives, legacy encoded NPZs and raw CTTs in order.

    A limit counts *instances*, not archive files. Legacy encoded files still
    need their sibling CTT for exact scoring; split archives are self-contained.
    """
    if limit is not None and limit < 1:
        raise ValueError("Instance limit must be positive")
    instances = list(islice(_iter_instances(paths, require_problems), limit))
    if not instances:
        raise ValueError("No CTT instances loaded")
    return instances


def load_examples(paths: List[str]) -> List[Dict[str, np.ndarray]]:
    """Load model arrays from split archives or legacy single-instance files."""
    return [instance.arrays for instance in load_instances(paths, require_problems=False)]


def _lecture_tag(batch: Dict[str, np.ndarray], rng: np.random.Generator, mode: str) -> np.ndarray:
    """Random identity tag per course, per lecture, or none."""
    course = batch["course_membership"].astype(np.float32)
    B, N, C = course.shape
    if mode == "course":
        return course @ rng.standard_normal((B, C, TAG_DIM), dtype=np.float32)
    if mode == "lecture":
        return rng.standard_normal((B, N, TAG_DIM), dtype=np.float32) * batch["node_mask"][..., None]
    if mode == "none":
        return np.zeros((B, N, TAG_DIM), dtype=np.float32)
    raise ValueError(f"unknown lecture_tag {mode!r}")


def collate(examples: List[Dict[str, np.ndarray]], rng: np.random.Generator, lecture_tag: str = "course") -> Dict[str, torch.Tensor]:
    """Pad examples into a batch with node/room masks."""
    batch = {k: _pad_stack([ex[k] for ex in examples]) for k in examples[0]}
    batch["node_mask"] = _length_mask([len(ex["n_students"]) for ex in examples])
    batch["room_mask"] = _length_mask([len(ex["room_capacity"]) for ex in examples])
    batch["lecture_tag"] = _lecture_tag(batch, rng, lecture_tag)
    return {k: torch.from_numpy(v) for k, v in batch.items()}
