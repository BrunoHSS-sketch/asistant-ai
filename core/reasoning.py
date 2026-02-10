import requests

class Reasoning:
    def __init__(self, model="glm"):
        self.model = model

    def generate(self, prompt):
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False
            }
        )
        data = response.json()
        # Corrigido: acessar o campo certo
        return data["message"]["content"]
