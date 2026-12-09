"""Versioned, pickle-free NPZ datasets containing complete CTT instances.

UTF-8 byte buffers plus offsets avoid object arrays and fixed-width string
padding. Text and reference JSON are lossless; model features are encoded on
load, so storage is independent of model-specific feature layouts.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

FORMAT = "erm-itc-ctt"
VERSION = 1


@dataclass
class CTTArchive:
    texts: list[str]
    references: list[str]
    manifest: dict
    project_to_ud2: bool = False
    encoding_seed: int = 0


def _pack(strings):
    chunks = [s.encode("utf-8") for s in strings]
    offsets = np.concatenate(([0], np.cumsum([len(s) for s in chunks], dtype=np.int64)))
    return np.frombuffer(b"".join(chunks), dtype=np.uint8), offsets


def _unpack(data, offsets):
    if (data.dtype != np.uint8 or data.ndim != 1 or offsets.dtype != np.int64
            or offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0
            or offsets[-1] != len(data) or np.any(np.diff(offsets) < 0)):
        raise ValueError("Invalid CTT archive string offsets")
    blob = data.tobytes()
    return [blob[a:b].decode("utf-8") for a, b in zip(offsets[:-1], offsets[1:])]


def save_archive(path, texts, *, references=None, manifest=None, project_to_ud2=False, encoding_seed=0):
    """Write a fresh compressed archive, retaining text and reference bytes."""
    texts = list(texts)
    references = [""] * len(texts) if references is None else list(references)
    manifest = {} if manifest is None else manifest
    if not texts or len(references) != len(texts):
        raise ValueError("Need nonempty texts and one reference entry per instance")
    if "instances" in manifest and len(manifest["instances"]) != len(texts):
        raise ValueError("Manifest and instance counts differ")
    data, offsets = _pack(texts)
    refs, ref_offsets = _pack(references)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing datasets from accidental replacement.
    with path.open("xb") as stream:
        np.savez_compressed(stream, archive_format=np.asarray(FORMAT), format_version=np.asarray(VERSION),
                            ctt_data=data, ctt_offsets=offsets, reference_data=refs, reference_offsets=ref_offsets,
                            manifest_data=np.frombuffer(json.dumps(manifest, sort_keys=True).encode(), dtype=np.uint8),
                            project_to_ud2=np.asarray(project_to_ud2), encoding_seed=np.asarray(encoding_seed))


def read_archive(path, *, include_references=True):
    """Load a split without extracting any files or enabling NumPy pickle."""
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["archive_format"]) != FORMAT or int(archive["format_version"]) != VERSION:
            raise ValueError(f"Unsupported CTT archive format/version: {path}")
        texts = _unpack(archive["ctt_data"], archive["ctt_offsets"])
        references = (_unpack(archive["reference_data"], archive["reference_offsets"])
                      if include_references else [""] * len(texts))
        manifest = json.loads(archive["manifest_data"].tobytes().decode("utf-8"))
        if len(references) != len(texts) or ("instances" in manifest and len(manifest["instances"]) != len(texts)):
            raise ValueError("CTT archive instance counts differ")
        return CTTArchive(texts, references, manifest, bool(archive["project_to_ud2"]), int(archive["encoding_seed"]))
