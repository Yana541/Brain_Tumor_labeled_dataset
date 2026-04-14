# Contributing

Thanks for improving the project.

## Local Checks

Before opening a pull request, run:

```bash
python3 -m py_compile brain_tumor_yolo_cpu_pipeline.py
python3 -m unittest discover -s tests
```

## Data Policy

Do not commit local datasets, generated workspaces, YOLO runs, model weights, caches, or logs. Keep reproducible code and documentation in Git, and keep generated outputs local unless a small selected result is intentionally added to documentation.

## Code Style

Keep changes focused. Prefer clear names, small helper functions, and command-line options for user-tunable training settings.
