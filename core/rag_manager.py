import os
import numpy as np
from sentence_transformers import SentenceTransformer, util
from utils.logger import logger


class RAGManager:
    def __init__(self, knowledge_folder="knowledge"):
        self.knowledge_folder = knowledge_folder

        # Modelo leve e muito rápido para produção
        # Roda na CPU sem problema
        logger.info("Carregando modelo de embeddings (Sentence Transformers)...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')

        self.chunks = []
        self.embeddings = []

        self.load_knowledge()

    def load_knowledge(self):
        """Lê os arquivos e cria o índice vetorial na RAM"""
        if not os.path.exists(self.knowledge_folder):
            os.makedirs(self.knowledge_folder)
            logger.warning(f"Pasta '{self.knowledge_folder}' criada. Adicione arquivos .txt lá.")
            return

        logger.info(f"Indexando RAG na pasta: {self.knowledge_folder}")

        all_text = []

        # Lê os arquivos
        for filename in os.listdir(self.knowledge_folder):
            if filename.endswith(".txt"):
                path = os.path.join(self.knowledge_folder, filename)
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        logger.info(f"Carregado: {filename} ({len(content)} chars)")
                        all_text.append(content)
                except Exception as e:
                    logger.error(f"Erro ao ler {filename}: {e}")

        # Chunking (Divisão do texto)
        # Usamos 500 caracteres com 50 de sobreposição para não cortar o contexto
        for text in all_text:
            for i in range(0, len(text), 450):
                chunk = text[i:i + 450].strip()
                if chunk:
                    self.chunks.append(chunk)

        # Gera embeddings de uma só vez (Muito mais rápido que loop)
        logger.info(f"Gerando embeddings para {len(self.chunks)} chunks...")
        self.embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True)

        logger.success(f"RAG pronto. {len(self.chunks)} chunks na memória.")

    def search(self, query, top_k=1):
        """
        Busca o chunk mais similar instantaneamente.
        """
        if not self.chunks:
            return None

        try:
            # Gera embedding da pergunta (Demora ~20ms)
            query_embedding = self.embedder.encode(query, convert_to_numpy=True)

            # Busca semântica usando cosseno (Demora ~5ms)
            # O util.cos_sim é otimizado C++ por baixo dos panos
            cos_scores = util.cos_sim(query_embedding, self.embeddings)[0]

            # Pega os top K maiores resultados
            top_results = np.argpartition(-cos_scores, range(top_k))[0:top_k]

            results = []
            for idx in top_results:
                score = cos_scores[idx]
                # Score > 0.4 é um bom corte para ser relevante
                if score > 0.4:
                    results.append(self.chunks[idx])

            return "\n\n".join(results)

        except Exception as e:
            logger.error(f"Erro na busca RAG: {e}")
            return None
