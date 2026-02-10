from abc import ABC, abstractmethod

class SkillBase(ABC):
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def evaluate(self, text: str) -> bool:
        pass

    @abstractmethod
    def execute(self, text: str) -> str:
        """Executa a lógica e RETORNA o texto para ser falado."""
        pass