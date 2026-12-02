"""Where task files live. Kept free of web imports so the command line can use it."""

from pathlib import Path


def task_folders(tasks_root: Path) -> dict[str, Path]:
    """The task root and its direct subfolders that contain task files."""
    if not tasks_root.is_dir():
        return {}
    candidates = [tasks_root, *sorted(p for p in tasks_root.iterdir() if p.is_dir())]
    return {("main" if p == tasks_root else p.name): p for p in candidates if any(p.glob("*.yaml"))}
