# Project Audit

Date: 2026-04-14

## Summary

The project is now prepared for GitHub as a code-focused repository. Local data, model weights, training outputs, caches, and preview artifacts are excluded from Git. The repository contains the pipeline code, dependency list, documentation, contribution notes, dataset format notes, and a lightweight dataset validation test.

## Current Structure

- Source code: `brain_tumor_yolo_cpu_pipeline.py`
- Dataset notes: `DATASET.md`
- Dependencies: `requirements.txt`
- Dataset validation tests: `tests/test_dataset_labels.py`
- Contribution notes: `CONTRIBUTING.md`
- Local dataset: `dataset/` ignored by Git
- Generated workspace: `brain_tumor_workspace/` ignored by Git
- Generated YOLO runs: `runs/` ignored by Git
- Local YOLO weights: `*.pt` ignored by Git

Approximate local size:

| Path | Size |
| --- | ---: |
| `dataset/` | 58 MB |
| `brain_tumor_workspace/` | 191 MB |
| `runs/` | 3.7 MB |
| `yolo11n.pt` | 5.4 MB |
| `yolo11n-cls.pt` | 5.6 MB |
| Full folder | 263 MB |

## GitHub Readiness

Ready:

- Main script is present and readable.
- README explains setup, validation, CLI usage, outputs, metrics, and medical disclaimer.
- Dataset is excluded from Git and documented as a local input.
- Generated output folders are excluded from Git.
- Model weights and caches are excluded from Git.
- Dependencies are listed in `requirements.txt`.
- A lightweight unittest check validates class folders and YOLO label format.
- Contribution notes describe local checks and data policy.

Fixed:

- Added `.gitignore`.
- Added `dataset/` to `.gitignore`.
- Excluded generated output folders: `brain_tumor_workspace/`, `runs/`.
- Excluded model weights and caches: `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.cache`.
- Added `requirements.txt`.
- Added README with setup, validation, CLI commands, dataset summary, and current metrics.
- Added `DATASET.md`.
- Added `CONTRIBUTING.md`.
- Added `tests/test_dataset_labels.py`.
- Added command-line arguments to avoid editing `CONFIG` for common settings.
- Fixed detection class-id remapping so prepared YOLO labels match the generated dataset YAML.
- Treat `notumor` as negative detection examples with empty label files.

Still useful later:

- Pin dependency versions after testing in a clean environment.
- Add a smaller demo dataset if a runnable example is needed without local data.
- Add CI after the project is pushed to GitHub.
- Add richer tests for split generation if the pipeline grows.

## Open Source Standards Check

| Item | Status | Notes |
| --- | --- | --- |
| README | Done | Includes purpose, setup, validation, run command, metrics, and disclaimer. |
| Dependency file | Done | `requirements.txt` is present. |
| Git ignore rules | Done | Dataset, generated outputs, model binaries, and caches are ignored. |
| Reproducibility | Partial | Seed is fixed; dependency versions are not pinned yet. |
| Tests | Basic | Dataset structure and YOLO label checks are present. |
| Dataset docs | Done | `DATASET.md` documents expected local structure. |
| Contribution guide | Done | `CONTRIBUTING.md` is present. |
| CLI | Basic | Common settings and pipeline modes can be passed as command-line options. |

Supported pipeline modes:

- `--mode all`
- `--mode classification`
- `--mode detection`

## Output Folder Policy

The following local paths are excluded from Git:

- `dataset/`
- `brain_tumor_workspace/`
- `runs/`
- `*.pt`
- `*.cache`

These folders and files can remain local and be used to prepare screenshots, metrics tables, or project descriptions. They should not be committed unless selected result files are intentionally copied into a documentation folder such as `docs/results/`.

Older detection runs created before the class-id remapping fix should be treated as stale. Use the latest corrected detection metrics generated after the remap fix.

## Suggested GitHub Upload Flow

From the project folder:

```bash
git init
git status
git add .
git status
git commit -m "Initial project release"
```

Before committing, confirm that `git status` does not show `dataset/`, `brain_tumor_workspace/`, `runs/`, or `*.pt` files.
