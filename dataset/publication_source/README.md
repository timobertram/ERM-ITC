# Publication generator inputs

Source: De Coster, Musliu, Schaerf, Schoisswohl and Smith-Miles,
[Algorithm selection and instance space analysis for curriculum-based course timetabling](https://doi.org/10.1007/s10951-021-00701-x),
Journal of Scheduling 25, 35–58 (2022), published online September 2021.

The [upstream archive](https://cdlab-artis.dbai.tuwien.ac.at/papers/cb-ctt/cb_ctt_instance_space_analysis.tar.gz)
has SHA-256 `75d4228d9b674332d8a601ade9d80183740621e8162069cc19273c08dc749a96`.

- [random_generator.py](random_generator/udine_real/gen/random_generator.py) is
  **unmodified** upstream source, SHA-256
  `c2a0c2397418999f687a4d75783ba1b501f33100ac01ed79a5d73f39a7d0b142`.
  Its original copyright and LGPL notice are retained: Copyright 2010,
  the Regents of the University of Arizona; written by Leo Lopes from the
  original generator by Jakub Mareček. See the upstream
  [Udine generator project](https://code.google.com/archive/p/udinettgen/).
  A copy of the [GNU LGPL 2.1 text](COPYING.LESSER) is included; the source
  notice does not specify a particular LGPL version.
  The preparation script applies four checked compatibility/deterministic
  ordering substitutions in memory; this file is not intended as a Python 3 CLI.
- [eligible_profiles.json](eligible_profiles.json) contains the two eligible
  real-world rows (`EasyAcademy11`, `Fis0506-1`) from the archive's
  `random_generator/udine_real/used_instances.csv` (original SHA-256
  `cf7d94da93ade863c031dee90b28bcd34bbadae04eb4293b78b785dc058d8003`).
  Selection matches `ucsp_diff-itc`: names in the real-instance collection,
  five days, and five or six periods per day; sorted and deduplicated by name.

The easy/medium parameter restrictions and solver pipeline are ported from
`ucsp_diff-itc`, not the publication's PCA parameter-sampling procedure.
The pinned C++ solver and EasyLocal sources are downloaded separately by
[the build script](../../scripts/build_cb_ctt_solver.py), retaining their licenses.
