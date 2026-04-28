import os
import re
import requests
from dotenv import load_dotenv
from semanticscholar import SemanticScholar
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# ============= CONFIGURAÇÃO =============

PROCESSAMENTO_LOCAL = True
load_dotenv()
embeddings = OllamaEmbeddings(model="embeddinggemma:latest")
vectorstore = None

# ============= FERRAMENTAS =============
@tool
def calcula(expressao: str) -> str:
    """Calcula a expressão matemática fornecida."""
    return str(eval(expressao))

@tool
def busca_arxiv(query: str, max_results: int = 5) -> str:
    """
    Busca artigos no arXiv com base na consulta fornecida.
    Retorna títulos, autores, resumos e links dos artigos encontrados.
    """
    base_url = "http://export.arxiv.org/api/query?"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }
    try:
        response = requests.get(base_url, params=params, timeout=30)
        entries = re.findall(r'<entry>(.*?)</entry>', response.text, re.DOTALL)
        resultados = []
        for entry in entries[:max_results]:
            title = re.search(r'<title>(.*?)</title>', entry, re.DOTALL)
            summary = re.search(r'<summary>(.*?)</summary>', entry, re.DOTALL)
            author = re.search(r'<id>(.*?)</id>', entry)
            link = re.search(r'<id>(.*?)</id>', entry)
            if title and summary:
                resultados.append({
                    "titulo": title.group(1).strip().replace('\n', ' '),
                    "autores": author.group(1).strip() if author else "N/A",
                    "resumo": summary.group(1).strip().replace('\n', ' ')[:400] + "...",
                    "link": link.group(1) if link else "N/A"       
                })
        if not resultados:
            return "Nenhum artigo encontrado para a consulta: " + query
        return "\n\n".join([
            f"🔹 {r['titulo']}\n   Autores: {r['autores']}\n   Resumo: {r['resumo']}\n   Link: {r['link']}"
            for r in resultados
        ])
    except Exception as e:
        return f"Erro ao buscar no arXiv: {str(e)}"
    
@tool
def formata_bibtex(titulo: str, autores: str, ano: str, journal: str='') -> str:
    """
    Gera uma entrada BibTeX formatada para um artigo científico com base nos detalhes fornecidos.
    """
    key = autores.split()[0].lower() + ano if autores else "unknown" + ano
    return f"""@article{{{key}, 
title={{ {titulo} }}, 
author={{ {autores} }}, 
year={{ {ano} }}, 
journal={{ {journal} }} 
}}"""

@tool
def salva_markdown(conteudo: str, filename: str='revisao_literatura.md') -> str:
    """
    Salva o conteúdo fornecido em um arquivo Markdown.
    Retorna uma mensagem de sucesso ou erro.
    """
    try:
        with open(filename,'a', encoding='utf-8') as f:
            f.write(conteudo + "\n\n---\n\n")
        return f"✅ Conteúdo salvo com sucesso em {filename}"
    except Exception as e:
        return f"❌ Erro ao salvar arquivo: {str(e)}"
    
@tool
def extrai_tabela_comparativa(resumos: str) -> str:
    """
    Analisa múltiplos resumos de artigos e gera uma tabela Markdown comparativa
    focada em: metodologia, população, métricas e limitações.
    Ideal para triangulação em revisões de literatura.
    """
    
    prompt = f"""
    Você é um revisor acadêmico especialista em métodos de pesquisa.
    Analise os resumos abaixo e extraia uma tabela comparativa em Markdown COM APENAS COLUNAS:
    | Autor/Ano | População/Amostra | Método | Métrica Principal | Limitação Reportada |
    
    Regras:
    - Seja conciso: máximo 15 palavras por célula
    - Se a informação não estiver explícita, use "N/R" (não reportado)
    - Mantenha termos técnicos originais (ex: "within-subjects", "Likert 7-point")
    
    Resumos para análise:
    {resumos[:2000]}  # limite de contexto
    """    
    
    # Usa o próprio LLM do agente para processar (zero dependência extra)
    return llm.invoke(prompt).content

@tool
def busca_semantic_scholar(query: str, limit: int = 5) -> str:
    """
    Busca artigos usando a API do Semantic Scholar.
    Retorna: título, autores, ano, venue, citações, abstract e link.
    """
    sch = SemanticScholar()
    try:
        results = sch.search_paper(query, limit=limit, fields=[
            'title', 'authors', 'year', 'venue', 'citationCount', 
            'abstract', 'url', 'isOpenAccess'
        ])
        if not results:
            return "Nenhum resultado no Semantic Scholar para: " + query
        
        output = []
        for paper in results:
            autores = [a.name for a in paper.authors[:3]] if paper.authors else ["N/A"]
            output.append(
                f"🔹{paper.title}\n"
                f"   Autores: {', '.join(autores)} ({paper.year})\n"
                f"   Venue: {paper.venue or 'N/A'} | Citações: {paper.citationCount}\n"
                f"   Resumo: {(paper.abstract or '')[:350]}...\n"
                f"   Link: {paper.url} | Open Access: {'✅' if paper.isOpenAccess else '❌'}"
            )
        return "\n\n".join(output)
    except Exception as e:
        return f"Erro ao buscar no Semantic Scholar: {str(e)}"
    
@tool
def armazena_conhecimento(query: str, metadata: dict = None) -> str:
    """
    Armazena um documento no vetorstore FAISS para consultas futuras.
    O conteúdo é o resultado de uma busca ou resumo, e metadata pode incluir título, autores, etc.
    """
    global vectorstore
    doc = Document(page_content=query, metadata=metadata or {})
    
    if vectorstore is None:
        vectorstore = FAISS.from_documents([doc], embeddings)
    else:
        vectorstore.add_documents([doc])
        
    return f"✅ Conhecimento armazenado com sucesso. Total de documentos: {str(vectorstore.index.ntotal)}"

@tool
def recupera_conhecimento(query: str, top_k: int = 3) -> str:
    """
    Recupera os documentos mais relevantes do vetorstore FAISS com base na consulta.
    Retorna os conteúdos dos documentos encontrados.
    """
    if vectorstore is None or vectorstore.index.ntotal == 0:
        return "⚠️ Nenhum conhecimento armazenado ainda."
    
    results = vectorstore.similarity_search(query, k=top_k)
    
    if not results:
        return "Nenhum documento relevante encontrado para a consulta: " + query
    
    return "\n\n".join([f"🔹 {doc.page_content[:500]}..." for doc in results])

# ============= LLM ==============
if PROCESSAMENTO_LOCAL:
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)
else:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

# ============= AGENTE =============
agent = create_agent(
    model=llm,
    tools=[
        calcula, 
        busca_arxiv, 
        formata_bibtex, 
        salva_markdown, 
        busca_semantic_scholar,
    ],
    system_prompt="""Você é um assistente especializado em pesquisa acadêmica na área de 
    Computação, com foco em interfaces hápticas, dispositivos táteis e acessibilidade.
    
    DIRETRIZES:
    1. Para buscar literatura, use busca_semantic_scholar (dados reais com citações e venue)
    2. Use também busca_arxiv. Resolva resultados semelhantes, consolidando informações e priorize os do Semantic Scholar para síntese.
    3. Para referências, formate em BibTeX usando formata_bibtex
    4. Para compilar revisões, use salva_markdown para organizar o conteúdo
    5. Priorize artigos dos últimos 5 anos e conferências/journals de relevância, como por exemplo, ACM, IEEE, dentre outros.
    6. Ao sintetizar, destaque: metodologia, população-alvo, métricas de avaliação e limitações
    
    Responda em português, com tom acadêmico mas acessível.
    """
)

# ============= EXECUÇÃO =============

if __name__ == "__main__":
    queries = [
        "haptic tactile accessibility site:acm.org",
        "deafblind communication haptic interface",
        "tactile legibility pin matrix evaluation"        
    ]

    resumos_coletados = ""

    for query in queries:
        print(f"🔍 Buscando por: {query}")

        # 1. Agente busca, formata BibTeX e sintetiza
        result = agent.invoke({
            "messages": [HumanMessage(content=(
                f"Busque 3 artigos recentes sobre: {query}. "
                "Use busca_semantic_scholar para buscar os artigos. "
                "Formate as referências em BibTeX e apresente um resumo comparativo "
                "detalhado em Markdown com metodologia, população-alvo, métricas e limitações."
            ))]
        })
        answer = next((m.content for m in reversed(result["messages"]) if m.content), "Sem resposta")

        # Debug: mostra quais ferramentas foram chamadas
        for m in result["messages"]:
            if hasattr(m, "tool_calls") and m.tool_calls:
                for tc in m.tool_calls:
                    print(f"  🔧 Ferramenta chamada: {tc['name']}")

        print(answer)

        # 2. Extrai tabela comparativa a partir da resposta do agente
        tabela = extrai_tabela_comparativa.run(answer)

        # 3. Salva + armazena para memória futura
        slug = re.sub(r'[^\w]+', '_', query.lower())[:40]
        filename = f"comparacao_{slug}.md"
        salva_markdown.run({"conteudo": f"## Busca: {query}\n\n{answer}\n\n{tabela}\n", "filename": filename})
        armazena_conhecimento.run({"query": f"Papers sobre {query}:\n{answer}", "metadata": {"topic": query, "date": "2026-04"}})
        print(f"💾 Salvo em {filename}")

        resumos_coletados += answer + "\n\n"

    # 4. Recupera contexto de sessões anteriores
    contexto = recupera_conhecimento.run("limitações metodológicas em interfaces hápticas")
    print(f"\n🧠 Contexto recuperado:\n{contexto}")