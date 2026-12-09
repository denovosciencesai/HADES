# Model files and integrity

The five pretrained models ship as Python pickles (`HADES/data/models/*.pkl`).
**Unpickling a file executes code contained in it.** Only load model files from a
source you trust — this repository, or a training run you produced yourself. That
applies in particular when you point `--models-dir` at a directory of models: if
the directory came from somewhere else, you are running whatever is in it.

## Published checksums

`HADES/data/models/SHA256SUMS` records the SHA-256 digest of every shipped model:

```
198cf5636c13c88436d194e7c1a683ab2a1a34e35e900f74c7fc4913dbd8549c  CatBoostClassifier.pkl
ddf301d728223c239bec40786715f4ea60a46db2e9ef0b0a17bcddc68c3243ad  HistGradientBoostingClassifier.pkl
b59285591d28d7fa45e21fe82d30dd034c10934a27bba2306c22f8d8ff5dc44d  LGBMClassifier.pkl
f815916e5ed3f042025d12ca6afeb211079624a0407efe29dc80c891d472cf4b  RandomForestClassifier.pkl
804adec9b7802b385d85e2efa4812ca1f63ff51a69d5b13e704b7053993e0497  XGBClassifier.pkl
```

It is a standard `sha256sum` file, so it can be checked without Python:

```bash
cd HADES/data/models && sha256sum -c SHA256SUMS
```

## Checking on load

`HADES_score` checks the models against that manifest before unpickling anything:

| `verify=` | Behaviour |
| --- | --- |
| `"auto"` (default) | Verify against `SHA256SUMS` when the model directory has one; warn on stderr when it does not. |
| `"require"` | A missing manifest — or a `.pkl` the manifest does not list — is an error. |
| `"off"` | Skip the check. |

A mismatch raises `ChecksumError` and nothing is loaded. The same choice exists on
the command line:

```bash
python HADES_CALCULATOR.py --verify require -i data_to_test.csv -o output.csv
```

## Your own trained models

Training does not write a manifest, so scoring with a model you trained yourself
prints a warning that the directory is unverified. To record its digests once:

```python
from HADES.integrity import write_manifest

write_manifest("quick_test_run/models")
```

After that the directory verifies like the shipped one.

## What this does and does not buy you

Checksums detect tampering and corruption, and they pin which bytes produced a
given set of scores. They do **not** make an untrusted pickle safe: a hostile file
whose digest matches the manifest still executes on load. Verification is only
meaningful if the manifest itself reached you through a channel you trust.
