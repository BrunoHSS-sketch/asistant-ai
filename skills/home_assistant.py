import requests
import json
import os
from skills.skill_base import SkillBase
from config.settings import settings
from utils.logger import logger


class HomeAssistantSkill(SkillBase):
    def __init__(self):
        super().__init__(name="Casa Inteligente")
        # Palavras que indicam que é um comando para a casa
        self.triggers = [
            "ligar", "desligar", "acender", "apagar",
        "temperatura", "trancar", "abrir", "fechar",
            "está ligado", "está desligado"
        ]

        # Carrega configurações do .env (tens de adicionar ao settings.py)
        self.url = os.getenv("HA_URL")
        self.token = os.getenv("HA_TOKEN")

    def evaluate(self, text: str) -> bool:
        return any(trigger in text.lower() for trigger in self.triggers)

    def execute(self, text: str) -> str:
        if not self.url or not self.token:
            return "Erro: Home Assistant não configurado no .env"

        logger.info(f"Enviando comando para o Home Assistant: {text}")

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        # Endpoint Mágico: Conversation Process
        # Ele processa linguagem natural, igual a uma Alexa
        api_endpoint = f"{self.url}/api/conversation/process"

        payload = {
            "text": text,
            "language": "pt"  # Força o idioma
        }

        try:
            response = requests.post(api_endpoint, headers=headers, json=payload)

            if response.status_code == 200:
                data = response.json()

                # O HA retorna a resposta da ação no campo 'speech'
                speech_response = data.get("speech", {}).get("plain", {}).get("speech", "")

                if speech_response:
                    return speech_response
                else:
                    return "Comando enviado, mas o Home Assistant não respondeu nada."
            else:
                logger.error(f"Erro HA: {response.status_code} - {response.text}")
                return "Não consegui conectar com a casa."

        except Exception as e:
            logger.error(f"Falha na conexão HA: {e}")
            return "Erro de comunicação com o servidor da casa."