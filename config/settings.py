import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    def __init__(self):
        self.model_size = os.getenv("MODEL_SIZE") or "small"
        self.language = os.getenv("LANGUAGE") or "pt"
        self.graph_engine = os.getenv("GRAPH_ENGINE") or "cpu"
        self.compute_type = os.getenv("COMPUTE_TYPE") or "int8"
        self.log_level = os.getenv("LOG_LEVEL") or "DEBUG"
        self.path_model_vad = os.getenv("PATH_MODEL_VAD") or None
        self.path_wake_word = os.getenv("PATH_WAKE_WORD") or None
        self.sampling_rate = int(os.getenv("SAMPLING_RATE")) or 16000

settings = Settings()