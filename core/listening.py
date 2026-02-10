import os
import time
import pyaudio
import torch
import numpy as np
import collections  # Necessário para o buffer de pré-roll

from openwakeword.model import Model
from faster_whisper import WhisperModel
from config.settings import settings
from utils.logger import logger


class Listening:
    def __init__(self):
        logger.info("Listening is running...")

        # --- AUDIO CONFIGURATION ---
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = settings.sampling_rate

        # Chunk Sizes
        # OWW prefere 1280 (80ms) para precisão, mas podemos tentar reduzir ligeiramente para latência se necessário
        self.CHUNK_WAKE_WORD = 1280
        # Menor chunk para VAD = resposta mais rápida ao parar de falar
        self.CHUNK_VAD = 512

        try:
            self.RATE = int(settings.sampling_rate)
        except (ValueError, TypeError):
            self.RATE = 16000
            logger.warning("Sampling rate inválido, usando padrão 16000.")

        # --- LOAD MODELS ---
        self.oww_model = None
        self.vad_model = None
        self.whisper_model = None

        self._loading_wake_word()
        self._loading_vad()
        self._loading_whisper()

        # Initialize PyAudio
        self.p = pyaudio.PyAudio()
        self.stream = None
        logger.info("Listening is ready...")

    def _loading_wake_word(self):
        logger.info("Loading wake-word model...")
        model_name = settings.path_wake_word

        if not model_name:
            model_name = "alexa_v0.1.onnx"
            logger.warning(f"Nome do modelo não definido no .env. Usando padrão: {model_name}")

        if not os.path.exists("models"):
            os.makedirs("models")

        model_path = os.path.join("models", model_name)

        if not os.path.isfile(model_path):
            logger.warning(f"Modelo '{model_name}' não encontrado. Baixando do Rhasspy...")
            try:
                url = f"https://raw.githubusercontent.com/rhasspy/openWakeWord-cpp/master/models/{model_name}"
                import urllib.request
                urllib.request.urlretrieve(url, model_path)
                logger.success(f"Download concluído: {model_path}")
            except Exception as e:
                logger.critical(f"Falha ao baixar modelo: {e}")
                if os.path.exists(model_path):
                    os.remove(model_path)
                raise e

        try:
            self.oww_model = Model([model_path])
            self.oww_model.reset()
            logger.success(f"Wake Word loaded: {model_name}")
        except Exception as e:
            logger.critical(f"Erro instanciar OWW: {e}")
            raise e

    def _loading_vad(self):
        logger.info("Loading VAD model...")
        try:
            self.vad_model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                trust_repo=True
            )
        except Exception as e:
            logger.critical(f"Erro VAD: {e}")
            raise e

    def _loading_whisper(self):
        logger.info("Loading Whisper model...")
        try:
            self.whisper_model = WhisperModel(
                settings.model_size,
                device=settings.graph_engine,
                compute_type=settings.compute_type
            )
        except Exception as e:
            logger.critical(f"Erro Whisper: {e}")
            raise e

    def _stop_stream(self):
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def _start_stream(self, chunk_size):
        self._stop_stream()
        # Loop de segurança para reiniciar stream no Windows (evita -9996 Invalid Input Device)
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self.stream = self.p.open(
                    format=self.FORMAT,
                    channels=self.CHANNELS,
                    rate=self.RATE,
                    input=True,
                    frames_per_buffer=chunk_size
                )
                return  # Sucesso
            except Exception as e:
                logger.warning(f"Tentativa {attempt + 1} de abrir stream falhou: {e}")
                time.sleep(0.1 * (attempt + 1))
                self.p = pyaudio.PyAudio()  # Reset PyAudio instance

        raise Exception("Falha crítica ao abrir stream de áudio após várias tentativas.")

    def _await_wake_word(self):
        """Loop infinito até ouvir a palavra mágica"""
        self._start_stream(self.CHUNK_WAKE_WORD)
        logger.info(f"💤 À espera de '{settings.path_wake_word}'...")

        if self.oww_model:
            self.oww_model.reset()

        # Limpa buffer inicial
        try:
            for _ in range(5):
                self.stream.read(self.CHUNK_WAKE_WORD, exception_on_overflow=False)
        except Exception:
            pass

        while True:
            try:
                data = self.stream.read(self.CHUNK_WAKE_WORD, exception_on_overflow=False)
                audio_int16 = np.frombuffer(data, dtype=np.int16)

                prediction = self.oww_model.predict(audio_int16)

                for model_name, confidence in prediction.items():
                    # OTIMIZAÇÃO: Reduzi de 0.7 para 0.5.
                    # 0.5 faz detectar mais rápido, mas exige que o microfone não tenha muito ruído de fundo.
                    if confidence > 0.5:
                        logger.info(f"⚡ Wake Word detetada! ({confidence:.2f})")
                        self.oww_model.reset()
                        return True
            except OSError:
                self._start_stream(self.CHUNK_WAKE_WORD)

    def _save_command(self):
        """Grava o áudio usando VAD com Buffer de Pré-roll para não cortar o início da frase."""

        # OTIMIZAÇÃO: Reduzi o sleep de 0.5s para 0.1s.
        # O Windows as vezes precisa de um respiro, mas 0.5s é perceptível para o usuário.
        time.sleep(0.1)

        self._start_stream(self.CHUNK_VAD)
        logger.info("🎤 A ouvir comando...")

        # OTIMIZAÇÃO: Buffer de Pré-roll (Circular Buffer)
        # Guarda os últimos 0.5 segundos de áudio antes da fala começar.
        # Isso resolve o problema de cortar a primeira sílaba ("Luz" -> "uz").
        pre_roll_duration = 0.5  # segundos
        pre_roll_max_len = int(self.RATE / self.CHUNK_VAD * pre_roll_duration)
        pre_roll_buffer = collections.deque(maxlen=pre_roll_max_len)

        audio_buffer = []
        chunks_silence = 0

        # OTIMIZAÇÃO: Ajuste do limite de silêncio
        # 20 chunks * 32ms = 640ms. É um bom equilíbrio.
        # Se você falar rápido, pode reduzir para 15.
        SILENCE_LIMIT = 20

        started_talking = False

        while True:
            try:
                data = self.stream.read(self.CHUNK_VAD, exception_on_overflow=False)

                # Adiciona sempre ao pré-roll (enquanto não enche)
                pre_roll_buffer.append(data)

                # Só adiciona ao buffer principal se já tiver detectado fala
                if started_talking:
                    audio_buffer.append(data)

                # Preparar áudio para o Silero VAD
                audio_int16 = np.frombuffer(data, dtype=np.int16)
                audio_float32 = audio_int16.astype(np.float32) / 32768.0

                probability = self.vad_model(torch.from_numpy(audio_float32), self.RATE).item()

                if probability > 0.5:
                    chunks_silence = 0
                    if not started_talking:
                        started_talking = True
                        # CRUCIAL: Quando detecta fala, transfere o pré-roll para o buffer principal
                        logger.debug("Início da fala detetado (usando pré-roll).")
                        audio_buffer.extend(list(pre_roll_buffer))
                else:
                    if started_talking:
                        chunks_silence += 1

                # Condição de parada
                if started_talking and chunks_silence > SILENCE_LIMIT:
                    logger.debug("Silêncio detetado. Fim da gravação.")
                    break

                # Timeout de segurança
                if not started_talking and len(pre_roll_buffer) > pre_roll_max_len + 50:
                    logger.debug("Timeout: Ninguém falou nada.")
                    return None

            except Exception as e:
                logger.error(f"Erro na gravação: {e}")
                break

        self._stop_stream()
        return b''.join(audio_buffer)

    def _transcribe(self, audio_bytes):
        if not audio_bytes:
            return None

        logger.debug("📝 Transcrevendo áudio...")

        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        try:
            # OTIMIZAÇÃO: vad_filter=True no Whisper ajuda a cortar silêncios extras no final
            # se o VAD do Silero falhar ou for muito permissivo.
            segments, _ = self.whisper_model.transcribe(
                audio_float32,
                beam_size=5,
                language=settings.language,
                vad_filter=True,
                # Parâmetros para o VAD interno do Whisper (caso use)
                vad_parameters={"min_silence_duration_ms": 500}
            )

            final_text = "".join([segment.text for segment in segments]).strip()

            if not final_text:
                return None

            logger.success(f"🗣️ Utilizador disse: '{final_text}'")
            return final_text

        except Exception as e:
            logger.error(f"Erro na transcrição: {e}")
            return None

    def listening(self):
        if self._await_wake_word():
            audio_data = self._save_command()
            if audio_data:
                text = self._transcribe(audio_data)
                return text
        return None
