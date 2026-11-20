"""
Pipeline = ordered, type-checked chain of stages.
Output of stage N is input to stage N+1.
"""
from __future__ import annotations
import json
from dataclasses import asdict
from typing import Any, Sequence

from pipekit.models.stage import StageContext
from .stage import Stage

class ChainError(TypeError):
    pass

class StageFailed(Exception):
    def __init__(self, stage: str, cause: BaseException):
        super().__init__(
            f"{stage}: {cause.__class__.__name__}: {cause}"
        )
        self.stage = stage
        self.cause = cause
        
class Pipeline:
    def __init__(self, stages: Sequence[Stage]):
        self.stages = list(stages)
        self._check_chain()
        
    @classmethod
    def from_names(cls, names: Sequence[str]) -> Pipeline:
        missing = [ n for n in names if n not in Stage.registry ]
        if missing:
            raise KeyError(
                f"Unknown stage(s): {missing}; known: {sorted(Stage.registry)}"
            )
        return cls(
            [ Stage.registry[n]() for n in names ]
        )
    
    def __or__(self, other: Stage) -> Pipeline:
        return Pipeline([*self.stages, other])
    
    @property
    def names(self) -> list[str]:
        return [
            s.name for s in self.stages
        ]
    
    def _check_chain(self) -> None:
        for prev, nxt, in zip(self.stages, self.stages[1:]):
            out_t, in_t = prev.output_type(), nxt.input_type()
            if in_t is not object and not issubclass(out_t, in_t):
                raise ChainError(
                    f"{prev.name} -> {out_t.__name__},"
                    f"but {nxt.name} expects {in_t.__name__}"
                )
            
    def run(self, ctx: StageContext, data: Any) -> Any:
        """
        run strictly sequential.
        Writes each stage's telemetry even when the stage fails.
        """
        tel_dir = ctx.work_dir / "telemetry"
        tel_dir.mkdir(parents=True, exist_ok=True)
        for i, stage in enumerate(self.stages):
            error = None
            try:
                data = stage.run(ctx, data)
            except BaseException as e:
                error = f"{e.__class__.__name__}: {e}"
                raise StageFailed(stage.name, e) if isinstance(e, Exception) else e
            finally:
                (tel_dir / f"{i:02d}_{stage.name}.json").write_text(json.dumps({
                    "stage": stage.name,
                    "completed": error is None,
                    "error": error,
                    "telemetry": asdict(stage.telemetry)
                },
                indent=2,
                    default=str
                ))
        return data