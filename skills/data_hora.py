from datetime import datetime
from skills.skill_base import SkillBase


class TimeSkill(SkillBase):
    def __init__(self):
        super().__init__(name="Data e Hora")
        self.triggers = ["horas", "hora", "dia", "data", "tempo"]

    def evaluate(self, text: str) -> bool:
        text = text.lower()
        for trigger in self.triggers:
            if trigger in text:
                return True
        return False

    def execute(self, text: str) -> str:
        # Lógica para obter a resposta
        now = datetime.now()

        if "hora" in text.lower():
            return f"Agora são {now.hour} horas e {now.minute} minutos."
        elif "dia" in text.lower() or "data" in text.lower():
            months = ["janeiro", "fevereiro", "março", "abril", "maio", "junho",
                      "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
            month_name = months[now.month - 1]
            return f"Hoje é dia {now.day} de {month_name}."
        else:
            return f"São {now.hour}:{now.minute}."