import time

from core.listening import Listening
from core.speak import Speaking
from skills.home_assistant import HomeAssistantSkill
from skills.learn import WikiSkill
from skills.ollama import OllamaSkill
from utils.logger import logger
from config.settings import settings
from skills.data_hora import TimeSkill


class Assistant:
    def __init__(self):
        logger.info(f"Starting core system...")

        # 1. Inicializa os Subsistemas
        self.ears = Listening()
        self.mouth = Speaking()

        # 2. Carrega as Habilidades (Cérebro)
        self.skills = [
            TimeSkill(),
            # WikiSkill(),
            HomeAssistantSkill(),
            OllamaSkill()
            # Adiciona novas skills aqui: WeatherSkill(), JokeSkill(), etc.
        ]

        self.is_running = False

    def _process_input(self, text):
        """
        Recebe o texto do utilizador e encontra a skill correta.
        Retorna a resposta em texto ou None se não entender.
        """
        if not text:
            return None

        logger.debug(f"Analyzing intent for: '{text}'")

        # Itera sobre todas as skills disponíveis
        for skill in self.skills:
            if skill.evaluate(text):
                logger.info(f"Skill match: {skill.name}")
                response_text = skill.execute(text)
                return response_text

        # Se nenhuma skill aceitar o comando
        logger.warning("No skill matched the request.")
        return "Desculpe, não entendi o que você quis dizer."

    def start(self):
        """Loop principal da Assistente"""
        self.is_running = True

        # Saudação inicial (opcional)
        self.mouth.speak("Sistemas online. Estou pronta.")

        try:
            while self.is_running:
                # 1. INPUT: Bloqueia até ouvir a Wake Word e o Comando
                # O método listening() já faz todo o trabalho pesado (WW -> VAD -> STT)
                user_text = self.ears.listening()

                # 2. PROCESSING: Descobre o que fazer
                if user_text:
                    response_text = self._process_input(user_text)

                    # 3. OUTPUT: Responde com voz neural
                    if response_text:
                        self.mouth.speak(response_text)
                        time.sleep(1.5)

        except KeyboardInterrupt:
            logger.warning("User forced shutdown (Ctrl+C).")
            self.mouth.speak("A desligar sistemas. Até logo.")
        except Exception as e:
            logger.critical(f"Critical failure in main loop: {e}")