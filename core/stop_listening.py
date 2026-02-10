import pyaudio
import torch
import numpy as np
import threading
import time

from openwakeword.model import Model
from config.settings import settings
from utils.logger import logger


class StopListener(threading.Thread):
    def __init__(self, stop_event, wake_word_model="alexa_v0.1.onnx"):
        super().__init__()
        self.stop_event = stop_event  # Evento para avisar quando deve parar de ouvir
        self.running = True
        self.chunk_size = 1280

        # Carrega o modelo OpenWakeWord
        try:
            model_path = f"models/{wake_word_model}"
            self.oww_model = Model([model_path])
            self.oww_model.reset()
            logger.info("Stop Listener: Pronto para ouvir comando de parada.")
        except Exception as e:
            logger.critical(f"Erro ao carregar StopListener: {e}")
            self.oww_model = None

        self.p = pyaudio.PyAudio()
        self.stream = None

    def run(self):
        """Loop da thread: Fica ouvindo até receber sinal de parada"""
        self._start_stream()

        while self.running and not self.stop_event.is_set():
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                audio_int16 = np.frombuffer(data, dtype=np.int16)

                if self.oww_model:
                    # Detecta a palavra de comando
                    prediction = self.oww_model.predict(audio_int16)
                    for model_name, confidence in prediction.items():
                        if confidence > 0.5:  # Limite de confiança
                            logger.info("🛑 Comando de PARADA detectado pelo microfone!")
                            self.stop_event.set()  # Sinaliza para o Speaking parar
                            self.oww_model.reset()
                            break  # Sai do loop interno

            except Exception as e:
                logger.error(f"Erro no StopListener: {e}")
                self._start_stream()

        self._stop_stream()

    def _start_stream(self):
        try:
            self._stop_stream()  # Garante limpeza
            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=settings.sampling_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
        except Exception as e:
            logger.error(f"Erro ao abrir stream StopListener: {e}")

    def _stop_stream(self):
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
            self.stream = None

    def stop(self):
        """Método público para encerrar a thread"""
        self.running = False
        self.stop_event.set()
