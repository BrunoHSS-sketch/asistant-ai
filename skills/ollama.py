import ollama
from core.rag_manager import RAGManager  # Importe o novo gerenciador
from utils.logger import logger


class OllamaSkill:
    def __init__(self):
        self.name = "Ollama Chat + RAG"
        self.model = "phi3"

        self.history = []

        # Inicializa o RAG
        self.rag = RAGManager(knowledge_folder="knowledge")
        self.answer_cache = {}
        self.system_prompt = (
            "Você uma assistente de voz. "
            "Responda em Português do Brasil. "
            "Se a pergunta puder ser respondida com os CONHECIMENTO_FORNECIDO, use exclusivamente essas informações. "
            "Se os conhecimentos não tiverem a resposta,busque informações externa, mas informe sempre que realizar essas buscas. "
            "Respostas curtas e diretas."
        )
        logger.info(f"Skill '{self.name}' initialized.")

    def evaluate(self, text: str) -> bool:
        return True

    def execute(self, text: str) -> str:
        try:

            if text in self.answer_cache:
                logger.debug("Resposta encontrada no cache.")
                return self.answer_cache[text]
            # 1. Busca no RAG (Memória de fatos)
            rag_context = self.rag.search(text)

            # 2. Monta o contexto do sistema
            messages = [{'role': 'system', 'content': self.system_prompt}]

            # 3. Injeta o RAG no histórico como se fosse o "sistema" sabendo os fatos
            if rag_context:
                # Cria uma mensagem "system" extra com o conhecimento
                # Isso é mais eficiente do que encher o history do usuário
                context_msg = {'role': 'system', 'content': f"CONHECIMENTO_FORNECIDO:\n{rag_context}"}
                messages.append(context_msg)
                logger.debug("Contexto RAG injetado.")

            # 4. Adiciona o histórico de conversa recente (Memória de bate-papo)
            # Cortamos o histórico para não estourar o limite de tokens
            messages.extend(self.history[-6:])

            # 5. Adiciona a pergunta atual
            messages.append({'role': 'user', 'content': text})

            # 6. Consulta o Ollama
            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={'num_predict': 120, 'temperature': 0.3}
            )

            answer = response['message']['content'].strip()

            # 7. Salva no histórico (sem incluir o RAG no histórico para não poluir)
            self.history.append({'role': 'user', 'content': text})
            self.history.append({'role': 'assistant', 'content': answer})
            self.answer_cache[text] = answer
            logger.success(f"Alexa AI: {answer}")
            return answer

        except Exception as e:
            logger.error(f"Error in OllamaSkill: {e}")
            return "Houve um erro na conversa."
