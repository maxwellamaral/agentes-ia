import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool

PROCESSAMENTO_LOCAL = True
load_dotenv()


# Este é o coração do agente: a função que ele pode usar para calcular expressões matemáticas.
# O agente pode chamar essa função sempre que precisar de uma resposta para uma 
# expressão matemática.

@tool
def calcula(expressao: str) -> str:
    """Calcula a expressão matemática fornecida."""
    return str(eval(expressao))

if PROCESSAMENTO_LOCAL:
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)
else:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

# A LLM decidirá quando usar a ferramenta "calcula" para resolver expressões matemáticas. 
# Ele passa os parâmetros necessários para a ferramenta e recebe a resposta de volta, 
# que pode então usar para responder à pergunta do usuário.

agent = create_agent(
    model=llm,
    tools=[calcula],
    system_prompt="Você é um assistente útil. Use ferramentas quando necessário.",
)

result = agent.invoke({"messages": [{"role": "user", "content": "Qual é o resultado de 2 + 2 * 3?"}]})
answer = next((m.content for m in reversed(result["messages"]) if m.content), "Sem resposta")
print(answer)
