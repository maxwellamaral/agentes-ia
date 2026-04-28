# crew_academica.py
import os
import re
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ============= CONFIGURAÇÃO =============
load_dotenv()
PROCESSAMENTO_LOCAL = True

# LLM local (otimizado para RTX 4060 8GB)
_ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
llm = LLM(
    model="ollama/qwen2.5:7b",
    base_url=_ollama_url,
    temperature=0.1
    ) if PROCESSAMENTO_LOCAL else LLM(
        model="gemini/gemini-2.5-flash-lite", 
        api_key=os.environ.get("GOOGLE_API_KEY"), 
        temperature=0.1
        )

# Embeddings para memória vetorial
embeddings = OllamaEmbeddings(model="nomic-embed-text")  # leve e eficiente
FAISS_PATH = "faiss_knowledge"
vectorstore = None
if os.path.exists(FAISS_PATH):
    try:
        vectorstore = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    except Exception:
        vectorstore = None

# ============= FERRAMENTAS (reutilizando sua lógica) =============

@tool("busca_arxiv")
def busca_arxiv(query: str, limit: int = 3) -> str:
    """Busca artigos no arXiv com metadados acadêmicos."""
    limit = min(limit, 3)  # cap para não sobrecarregar contexto
    try:
        import arxiv
        client = arxiv.Client(num_retries=1, page_size=limit)
        search = arxiv.Search(query=query, max_results=limit,
                              sort_by=arxiv.SortCriterion.Relevance)
        output = []
        for paper in client.results(search):
            autores = [a.name for a in paper.authors[:2]]
            output.append(
                f"🔹 {paper.title} ({paper.published.year})\n"
                f"   {', '.join(autores)} | arXiv | {paper.entry_id}\n"
                f"   {paper.summary[:150]}\n"
                f"   {paper.entry_id}"
            )
        return "\n\n".join(output) if output else "Nenhum resultado encontrado."
    except Exception as e:
        return f"Erro: {str(e)}"

@tool("extrai_tabela_comparativa")
def extrai_tabela_comparativa(resumos: str) -> str:
    """Gera tabela Markdown comparativa a partir dos resumos fornecidos."""
    linhas = [l.strip() for l in resumos.strip().split("\n") if l.strip()]
    header = "| # | Trecho do Resumo |\n|---|---|\n"
    rows = "".join(f"| {i+1} | {linha[:120]} |\n" for i, linha in enumerate(linhas[:15]))
    return (
        "## Tabela Comparativa\n\n"
        "| Autor/Ano | Método | Métrica | Limitação |\n"
        "|-----------|--------|---------|-----------|\n"
        "| N/R | N/R | N/R | N/R |\n\n"
        "### Trechos dos Resumos\n\n"
        + header + rows
        + "\n> Nota: preencha as colunas com base nos dados de cada paper acima."
    )

@tool("salva_markdown")
def salva_markdown(conteudo: str, filename: str = "revisao.md") -> str:
    """Salva conteúdo em arquivo Markdown."""
    try:
        with open(filename, "a", encoding="utf-8") as f:
            f.write(conteudo + "\n\n---\n\n")
        return f"✅ Salvo em {filename}"
    except Exception as e:
        return f"❌ Erro: {str(e)}"

@tool("formata_bibtex")
def formata_bibtex(titulo: str, autores: str, ano: str, journal: str = "") -> str:
    """Gera entrada BibTeX formatada."""
    key = re.sub(r'[^a-zA-Z0-9]', '', autores.split()[0].lower() + ano)
    return f"""@article{{{key},
  title={{{titulo}}},
  author={{{autores}}},
  journal={{{journal}}},
  year={{{ano}}}
}}"""

@tool("armazena_conhecimento")
def armazena_conhecimento(texto: str, topic: str = "geral") -> str:
    """Armazena insights em memória vetorial FAISS e persiste em disco."""
    global vectorstore
    doc = Document(page_content=texto, metadata={"topic": topic})
    if vectorstore is None:
        vectorstore = FAISS.from_documents([doc], embeddings)
    else:
        vectorstore.add_documents([doc])
    vectorstore.save_local(FAISS_PATH)
    return f"✅ Armazenado e salvo em {FAISS_PATH}/. Total: {vectorstore.index.ntotal} docs"

@tool("recupera_conhecimento")
def recupera_conhecimento(pergunta: str, k: int = 3) -> str:
    """Recupera contexto relevante da memória vetorial."""
    if vectorstore is None or vectorstore.index.ntotal == 0:
        return "⚠️ Memória vazia."
    docs = vectorstore.similarity_search(pergunta, k=k)
    return "\n\n".join([f"[{i+1}] {d.page_content[:400]}..." for i, d in enumerate(docs)])



# ============= AGENTES =============

researcher = Agent(
    role="Pesquisador Acadêmico",
    goal="Encontrar os papers mais relevantes e recentes sobre o tópico informado",
    backstory="""Você é especialista em bases acadêmicas (arXiv, Semantic Scholar, ACM DL).
    Sabe filtrar por relevância, citações e venue. Prioriza artigos dos últimos 5 anos
    e de conferências/journals de ponta (CHI, IEEE, ACM TOCHI, etc.).""",
    tools=[busca_arxiv],
    llm=llm,
    verbose=True,
    max_iter=3,
    allow_delegation=False
)

analyst = Agent(
    role="Analista Metodológico",
    goal="Comparar estudos, extrair padrões metodológicos e identificar lacunas de pesquisa",
    backstory="""Você é especialista em triangulação metodológica. 
    Analisa criticamente: desenho do estudo, população, métricas, validade e limitações.
    Seu foco é consistência e robustez para revisões de literatura.""",
    tools=[extrai_tabela_comparativa, recupera_conhecimento],
    llm=llm,
    verbose=True,
    max_iter=3,
    allow_delegation=False
)

writer = Agent(
    role="Redator Acadêmico",
    goal="Sintetizar achados em texto claro, formatar referências e organizar em Markdown",
    backstory="""Você domina normas acadêmicas (ABNT, APA), formatação BibTeX 
    e escrita técnica em português. Produz conteúdo pronto para inserção em artigos.""",
    tools=[formata_bibtex, salva_markdown],
    llm=llm,
    verbose=True,
    max_iter=3,
    allow_delegation=False
)

reviewer = Agent(
    role="Revisor de Consistência",
    goal="Validar triangulação, checar contradições e garantir qualidade acadêmica",
    backstory="""Você é o guardião da qualidade metodológica. 
    Verifica se conclusões são suportadas pelos dados, se limitações foram reportadas
    e se a síntese reflete fielmente os papers originais.""",
    tools=[armazena_conhecimento],
    llm=llm,
    verbose=True,
    max_iter=4,
    allow_delegation=False
)

# ============= TASKS =============

def criar_tasks(topico: str):
    return [
        Task(
            description=f'Busque 3 artigos sobre "{topico}" usando busca_semantic_scholar. Retorne título, autores, ano, venue e resumo.',
            expected_output="Lista de 3 papers com metadados",
            agent=researcher
        ),
        Task(
            description="Gere tabela comparativa (Autor/Ano|Método|Métrica|Limitação) dos papers. Use extrai_tabela_comparativa. Liste 2 lacunas metodológicas.",
            expected_output="Tabela Markdown + 2 lacunas",
            agent=analyst
        ),
        Task(
            description="Formate 1 entrada BibTeX do paper principal. Escreva síntese de 100 palavras em português. Salve em Markdown com salva_markdown.",
            expected_output="BibTeX + síntese 100 palavras em Markdown",
            agent=writer
        ),
        Task(
            description="Em 50 palavras: valide se limitações foram mencionadas. Use armazena_conhecimento com a síntese.",
            expected_output="Parágrafo curto de validação + confirmação de armazenamento",
            agent=reviewer
        )
    ]

# ============= EXECUÇÃO =============

if __name__ == "__main__":
    topicos = [
        "tactile pin matrix deafblind evaluation",
        "haptic feedback accessibility ACM IEEE",
        "tactile legibility user study methodology"
    ]
    
    for topico in topicos:
        print(f"\n🎯 Iniciando revisão sobre: {topico}")
        
        crew = Crew(
            agents=[researcher, analyst, writer, reviewer],
            tasks=criar_tasks(topico),
            process=Process.sequential,  # ou Process.hierarchical para mais autonomia
            verbose=True,
            memory=False  # desabilitado: requer OpenAI por padrão no crewai 1.x
        )
        
        result = crew.kickoff()
        
        # Salva resultado consolidado (todas as tasks, não só a última)
        slug = re.sub(r'[^\w]+', '_', topico.lower())[:30]
        labels = ["## Pesquisa", "## Análise Comparativa", "## Síntese e BibTeX", "## Revisão de Qualidade"]
        with open(f"crew_{slug}.md", "w", encoding="utf-8") as f:
            f.write(f"# Revisão: {topico}\n\n")
            for label, task_out in zip(labels, result.tasks_output):
                f.write(f"{label}\n\n{task_out.raw}\n\n---\n\n")
        
        print(f"✅ Concluído. Arquivo: crew_{slug}.md")