# CB-CTT 2021 easy / medium

These six self-contained NPZ archives contain only the **enhanced** `ucsp_diff-itc`
datasets from `easy_enhanced_v1` and `medium_enhanced_v1`:
**5,000 train / 500 validation / 500 test per difficulty**.
The original unenhanced archives have been replaced, not retained alongside them.
No instances were regenerated, reordered, re-split, or re-solved during import.
The original text, reference JSON, manifest records, generator seeds, source
checksums and source summaries are embedded in each archive. Every imported
reference was validated against both the strict solver adapter and ERM-ITC's
native evaluator, including agreement on the recorded soft objective.

These are size/pressure-restricted adaptations of the generator associated with
[De Coster et al.](https://doi.org/10.1007/s10951-021-00701-x), **not** the paper's
original 7,001-instance corpus or its full PCA-sampled difficulty distribution.
The imported references are the best validated results from 100 seeded greedy
trials plus the patched C++ soft optimizer (two-second optimization budget),
retaining the existing witness if a candidate fails validation or does not improve
it. They are **not certified soft-optimal solutions**. CP-SAT is available as a
feasibility fallback. All 12,000 imported references improve on the original
unenhanced witnesses; all problem texts and split ordering remain unchanged.
Time-limited regeneration need not reproduce identical solver outcomes.

Verified mean reference soft objective over all 6,000 instances per difficulty
(lower is better):

| Difficulty | Original | Enhanced |
| --- | ---: | ---: |
| Easy | 45.0112 | 0.4985 |
| Medium | 488.4745 | 7.3598 |

## Train and repair

From the repository root:

```bash
python pretrain_ctt.py --config config/ctt_cb_ctt_easy.yaml
python pretrain_ctt.py --config config/ctt_cb_ctt_medium.yaml
python pretrain_ctt.py --config config/ctt_cb_ctt_easy_pilot.yaml
python pretrain_ctt.py --config config/ctt_cb_ctt_easy_pilot_50k.yaml
python repair_ctt.py --config config/ctt_cb_ctt_medium.yaml --set val --limit 20 --batch-size 8
```

The supplied configs use validation only for model selection. For a final test
run, change the eval path to the corresponding `_test.npz`. The `--limit` option
counts instances, not archives. `training.eval_batch_size` bounds evaluation
memory; repair has its own `--batch-size`.

The [easy smoke pilot config](../../config/ctt_cb_ctt_easy_pilot.yaml) runs 1,024
optimizer steps with batch size 16, hidden size 128, and eight deep-supervision
steps per sampled batch. It loads the full 5,000-instance training split but
samples only 128 batches (2,048 instances, about 0.41 dataset passes), so this is
a pipeline smoke test, not a sufficient learning experiment. It evaluates the
500 validation instances every 256 steps (and at the final step); test is held
out. Checkpoints use a separate `ctt_cb_ctt_easy_pilot` filename prefix.

For a learning experiment, use the
[50k pilot config](../../config/ctt_cb_ctt_easy_pilot_50k.yaml): the same model,
batch size, objectives, seed, and initial learning rate, but 50,000 optimizer
steps (6,250 sampled batches, 100,000 instance exposures, about 20 dataset
passes). The cosine learning-rate schedule spans the full 50,000 steps.
Validation runs every 1,000 steps and at the final step; checkpoint writes run
every 5,000 steps, whenever validation hard violations improve, and at the end.
This starts a fresh run and uses the separate `ctt_cb_ctt_easy_pilot_50k` checkpoint
prefix, leaving smoke-run weights unchanged. Test remains held out.

**Training is unsupervised/constraint-loss-only: stronger reference schedules
are archived but are not consumed as training targets.**

## Archive schema (version 1)

[ctt_archive.py](../../dataset/ctt_archive.py) uses `np.savez_compressed` and
`allow_pickle=False`. No object arrays, extraction step, sibling repository, or
loose CTT files are needed. UTF-8 byte buffers plus int64 offsets store instance
texts and complete reference JSON documents. `manifest_data` is UTF-8 JSON;
`archive_format`, `format_version`, `project_to_ud2`, and `encoding_seed` describe
interpretation. Original `path`/`solution_path` manifest values are provenance,
not runtime file dependencies. Model arrays are produced with this repository's
encoder on load (seed 0 by default), rather than reusing the sibling repo's
incompatible JAX feature layout. References are retained for analysis/solvers,
not fed to the unsupervised training loss.

```python
import json
from dataset.ctt_archive import read_archive
from dataset.ctt_dataset import load_instances

a = read_archive('data/CB_CTT_2021/cb_ctt_2021_medium_val.npz')
assignment = json.loads(a.references[0])['assignment']
instances = load_instances(['data/CB_CTT_2021/cb_ctt_2021_medium_val.npz'], limit=8)
# instances[i].arrays, instances[i].problem, instances[i].name
```

Legacy single-instance `_encoded.npz` plus sibling `.ctt` files still work, as do
raw `.ctt` files and mixed input globs. Existing `load_examples` callers continue
to receive only feature dictionaries. This NPZ schema is intentionally distinct
from `ucsp_diff-itc`'s dense encoded NPZ schema.

To bundle other existing CTT files with the same loader (without references):

```bash
python -m dataset.ctt_encode data/ITC2007/real/*.ctt --archive artifacts/real.npz
```

## Generate / optimize / migrate

Generation uses the [bundled, pinned generator inputs](../../dataset/publication_source/README.md)
and needs no source repository or download. Use a fresh output directory:

```bash
# Portable feasibility-only run (NumPy + OR-Tools).
python scripts/prepare_cb_ctt_publication.py --difficulty medium \
  --output-dir artifacts/cb_ctt_new --medium-train 100 --medium-val 10 --medium-test 10 \
  --greedy-trials 20 --greedy-workers 4 --cp-sat-workers 4 --skip-soft-optimization

# Optional pinned C++ UD2 optimizer: git, make, g++, Boost.Program_options required.
python scripts/build_cb_ctt_solver.py --jobs 2
python scripts/prepare_cb_ctt_publication.py --difficulty easy \
  --output-dir artifacts/cb_ctt_optimized --easy-train 100 --easy-val 10 --easy-test 10 \
  --soft-seconds 2

# Improve references without changing problems or split membership.
python scripts/prepare_cb_ctt_publication.py --enhance-from data/CB_CTT_2021 \
  --difficulty medium --output-dir artifacts/cb_ctt_enhanced --soft-seconds 2

# Re-run the lossless import from legacy manifests/raw files (fresh destination).
python scripts/prepare_cb_ctt_publication.py --pack-from ../ucsp_diff-itc/data/course_timetabling/easy_enhanced_v1 \
  --difficulty easy --output-dir artifacts/cb_ctt_import
python scripts/prepare_cb_ctt_publication.py --pack-from ../ucsp_diff-itc/data/course_timetabling/medium_enhanced_v1 \
  --difficulty medium --output-dir artifacts/cb_ctt_import
```

The migration source paths above assume sibling checkouts; from a worktree,
use the absolute path to the source repository instead.

### Solver installation

No compiled solver binary is included in the repository changes. Python greedy
and CP-SAT adapters live in [cb_ctt_solvers.py](../../dataset/cb_ctt_solvers.py);
OR-Tools is declared in [pyproject.toml](../../pyproject.toml) and installed by
`uv sync`. The optional [C++ build script](../../scripts/build_cb_ctt_solver.py)
clones pinned revisions of `iolab-uniud/cb-ctt` and EasyLocal, applies the
warm-start/UD2-semantics patches, and compiles locally using `make`, `g++`, and
Boost.Program_options headers/library. It records source revisions and hashes
next to the binary. On Debian/Ubuntu the system build prerequisites can be
installed with `sudo apt-get install git build-essential libboost-program-options-dev`.

The result is `artifacts/cb_ctt_solver_build/cb-ctt/src/ctt.exe`, already the
preparation CLI's default solver path. This build directory (including binary,
downloaded sources, and build manifest) is Git-ignored. A local validation build
may exist in this worktree but is not shipped. Training on the supplied archives
does not invoke the C++ solver and needs no C++ build.

Generation keeps candidate JSONL, raw instances, references, and solver logs for
an audit trail in the output directory. Only the three final split NPZs are
needed for use/check-in; artifacts and default-output intermediate directories
are ignored by Git. Existing outputs are not overwritten. Greedy trial seeds
and candidate order are independent of worker counts; time-limited CP-SAT and
C++ results can vary with hardware/runtime. `UNKNOWN` is distinct from proven
infeasibility, and a validated reference is retained when optimization fails.

The optional `--archive-only --output-dir artifacts/cb_ctt_published` mode downloads
and verifies the original publication archive, then packs its 7,001 ECTT instances
into duplicate-safe 80/10/10 splits without references. `--archive PATH` reuses a
local tarball. ECTT projection to UD2 is explicit and ignores extended building,
double-lecture, daily-load, and room-restriction fields. The original corpus can
exceed this model's fixed encoding limits; archive import does not claim that
all published instances are model-compatible. `--source-dir PATH` supports a
full extracted upstream source in place of the bundled easy/medium inputs.
