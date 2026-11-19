from abc import ABC, abstractmethod

from pipekit.models.contract import Contract


class Scheduler(ABC):
    @abstractmethod
    def contracts(self) -> list[Contract]:
        """Every contract this schedule wants fulfilled. Order = suggested run order."""
