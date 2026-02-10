import os
import asyncio
import edge_tts
import pygame
import threading
import time

from utils.logger import logger
from config.settings import settings
from core.stop_listening import StopListener


class Speaking:
    def __init__(self):
        logger.info("Initializing Neural Speaking engine (Edge-TTS)...")

        # Evento para controle de parada por voz
        self.stop_event = threading.Event()

        # Inicializa o mixer do Pygame
        try:
            pygame.mixer.init()
            self._set_voice_language(settings.language)
            logger.success("Neural Speaking engine is ready.")
        except Exception as e:
            logger.critical(f"Error initializing audio driver: {e}")
            raise e

    def _set_voice_language(self, language_code):
        """
        Define a voz Neural baseada no idioma.
        """
        voice_map = {
            "pt": "pt-BR-FranciscaNeural",
            "en": "en-US-ChristopherNeural",
        }

        self.voice = voice_map.get(language_code.lower(), "en-US-ChristopherNeural")
        logger.debug(f"Neural Voice set to: {self.voice}")

    async def _generate_audio(self, text, output_file):
        """Método assíncrono para baixar o áudio"""
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_file)

    def speak(self, text):
        """
        Gera áudio neural e reproduz, com suporte a interrupção por voz.
        """
        if not text:
            return

        logger.info(f"Assistant: {text}")

        temp_file = "temp_speech.mp3"

        try:
            # 1. Gerar o arquivo de áudio (Requer Internet)
            asyncio.run(self._generate_audio(text, temp_file))

            # 2. Iniciar o Ouvinte de Parada (Background Thread)
            # Ele só roda enquanto o áudio está tocando
            stop_listener = StopListener(self.stop_event)
            stop_listener.start()

            # Pequeno delay para garantir que o microfone está aberto
            # (Necessário no Windows para evitar conflito de driver)
            time.sleep(0.5)

            # 3. Reproduzir o áudio
            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()

            # 4. Loop de reprodução com verificação de interrupção
            while pygame.mixer.music.get_busy():
                # VERIFICAÇÃO DE PARADA
                if self.stop_event.is_set():
                    pygame.mixer.music.stop()
                    logger.info("🛑 Fala interrompida por comando de voz.")
                    break

                pygame.time.Clock().tick(10)

            # 5. Limpeza
            # Encerra a thread do ouvinte
            self.stop_event.set()  # Garante que a thread pare
            stop_listener.join(timeout=1.0)  # Aguarda finalizar
            self.stop_event.clear()  # Reseta o evento para a próxima fala

            # Descarrega o arquivo
            pygame.mixer.music.unload()

        except Exception as e:
            logger.error(f"Error in Neural TTS: {e}")
