import wikipedia
from skills.skill_base import SkillBase
from config.settings import settings

class WikiSkill(SkillBase):
    def __init__(self):
        super().__init__(name="Wikipedia")
        # Configura para Português
        wikipedia.set_lang(settings.language)
        self.triggers = ["quem é", "quem foi", "o que é", "pesquisar sobre", "diga-me sobre", "pesquise sobre"]

    def evaluate(self, text: str) -> bool:
        return any(trigger in text.lower() for trigger in self.triggers)

    def execute(self, text: str) -> str:
        # Limpa o comando para pegar só o termo (Ex: "Quem foi Einstein" -> "Einstein")
        termo = text.lower()
        for trigger in self.triggers:
            termo = termo.replace(trigger, "").strip()

        if not termo:
            return "O que gostaria que eu pesquisasse?"

        try:
            # Pega apenas as 2 primeiras frases para não ficar a falar 1 hora
            summary = wikipedia.summary(termo, sentences=2)
            return f"Segundo a Wikipedia: {summary}"
        except wikipedia.exceptions.DisambiguationError:
            return "Encontrei muitos resultados para isso. Seja mais específico."
        except wikipedia.exceptions.PageError:
            return "Não encontrei nada sobre isso na Wikipedia."
        except Exception:
            return "Tive um problema ao conectar com a enciclopédia."