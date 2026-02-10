from core.assistant import Assistant
from utils.logger import logger

def main():
    try:
        # Instancia e inicia o orquestrador
        app = Assistant()
        app.start()

    except Exception as e:
        logger.critical(f"System failed to start: {e}")

if __name__ == "__main__":
    main()