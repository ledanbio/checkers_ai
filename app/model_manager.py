from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelManager:
    """
    Single place for model discovery / deletion.

    We treat any `checkers_model*.pth` in the project root as a candidate, including
    dynamically named DQN files like `checkers_model_best_XX.pth`.
    """

    project_root: Path

    @classmethod
    def from_project_root(cls) -> "ModelManager":
        # app/ lives in project root → parents[1] == project root
        return cls(project_root=Path(__file__).resolve().parents[1])

    def list_models(self) -> list[Path]:
        models = list(self.project_root.glob("checkers_model*.pth"))
        return sorted(models, key=lambda p: p.stat().st_mtime, reverse=True)

    def find_latest_model(self) -> Path | None:
        models = self.list_models()
        return models[0] if models else None

    def delete_all_models(self) -> int:
        deleted = 0
        for p in self.list_models():
            try:
                p.unlink()
                deleted += 1
            except OSError:
                # Ignore files we cannot delete
                continue
        return deleted


