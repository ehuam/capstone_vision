"""
Stage = one chainable component.
Subclasses define name, run() and telemetry_type.
"""

import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, get_type_hints

from pipekit.models.stage import StageContext, Telemetry

if TYPE_CHECKING:
    from .pipeline import Pipeline
    
class Stage(ABC):
    name: ClassVar[str] # set by each subclass
    telemetry_type: ClassVar[type[Telemetry]] = Telemetry
    registry: ClassVar[dict[str, type["Stage"]]] = dict()
    
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__: # only register subclasses that set a name
            if cls.name in Stage.registry:
                raise ValueError(f"duplicate stage name: {cls.name}")
            Stage.registry[cls.name] = cls
    
    def __init__(self) -> None:
        self.telemetry = self.telemetry_type()  # filled in by run()
        
    @abstractmethod
    def run(self, ctx: StageContext, data: Any) -> Any:
        """
        Annotate 'data' and the return type:
        Pipeline uses them to check the chain
        """
        pass
    
    @classmethod
    def input_type(cls) -> type:
        hints = get_type_hints(cls.run)
        data_param = list(
            inspect.signature(cls.run).parameters)[2] # self, ctx, <data>
        return hints.get(data_param, object) 
        
    @classmethod
    def output_type(cls) -> type:
        return get_type_hints(cls.run).get("return", object)
    
    def __or__(self, other: "Stage") -> "Pipeline":
        from .pipeline import Pipeline
        return Pipeline([self, other])
        
    