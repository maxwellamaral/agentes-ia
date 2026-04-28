# 🤖 Agentes de IA: Do Conceito à Prática

Repositório de aprendizado prático sobre construção de agentes de IA, com foco em **pesquisa acadêmica**, **triangulação metodológica** e **automação de revisão de literatura**.

---

## 📖 O que é um Agente de IA?

Diferente de um chatbot tradicional (que responde a prompts estáticos), um **agente de IA** é um sistema autônomo que **age em loop** para resolver tarefas complexas. Ele não apenas "gera texto": ele **planeja, executa, observa resultados e ajusta o rumo** até atingir o objetivo.

### 🔁 O Ciclo ReAct (Reasoning + Acting)
1. **Pensar**: O LLM analisa a tarefa e decide o próximo passo.
2. **Agir**: Chama uma ferramenta (função Python, API, banco de dados, etc.).
3. **Observar**: Recebe o resultado da ferramenta.
4. **Repetir**: Volta ao passo 1 até a tarefa estar completa ou um limite de iterações ser atingido.

---

## 🧩 Componentes Fundamentais

| Componente | Função | Exemplo no Projeto |
|-----------|--------|-------------------|
| **LLM (Cérebro)** | Raciocínio, planejamento e geração de linguagem | `qwen2.5:7b` (local) ou `gemini-2.5-flash-lite` (cloud) |
| **Tools (Ferramentas)** | Funções que o agente pode executar | `busca_semantic_scholar`, `extrai_tabela_comparativa`, `salva_markdown` |
| **Memory (Memória)** | Contexto de curto e longo prazo | Histórico de mensagens + `FAISS` (vetores persistentes) |
| **Orquestrador** | Gerencia o ciclo de execução e passagem de contexto | `LangChain` (single-agent) ou `CrewAI` (multi-agentes) |
| **System Prompt** | Define comportamento, tom e regras de negócio | Diretrizes acadêmicas, foco em triangulação e acessibilidade |

---

## 🚀 Evolução Prática (Nossa Jornada)

### 🔹 Nível 1: Agente Simples
- Uso de `langchain` + `ChatOllama`/`ChatGoogleGenerativeAI`
- Ferramentas básicas com decorator `@tool`
- Loop automático: o LLM decide **quando** e **como** chamar uma função
- Foco: entender o ciclo `input → tool → observation → output`

### 🔹 Nível 2: Pesquisa Acadêmica Estruturada
- Integração com APIs reais: arXiv, Semantic Scholar
- Geração de BibTeX, formatação Markdown, extração de tabelas comparativas
- Memória vetorial com `FAISS` + `OllamaEmbeddings` para persistência entre sessões
- Foco: evitar redundância e acumular conhecimento incremental

### 🔹 Nível 3: Multi-Agentes com CrewAI
Divisão de responsabilidades por papel especializado:
| Agente | Responsabilidade | Ferramentas |
|--------|----------------|-------------|
| 🔍 **Researcher** | Busca e filtra papers recentes | `busca_arxiv`, `busca_semantic_scholar` |
| 🧠 **Analyst** | Compara metodologias, identifica lacunas | `extrai_tabela_comparativa`, `recupera_conhecimento` |
| ✍️ **Writer** | Sintetiza, formata referências, gera Markdown | `formata_bibtex`, `salva_markdown` |
| ✅ **Reviewer** | Valida consistência e armazena insights | `armazena_conhecimento`, prompt de validação |

Fluxo **sequencial** ou **hierárquico**, com passagem explícita de contexto entre tarefas.

### 🔹 Nível 4: Integração com Ecossistema Acadêmico
- Exportação automática para Zotero via `pyzotero` (Web API)
- Sincronização de metadados (DOI, abstract, tags, coleções)
- Fallback com Better BibTeX para workflows locais headless

---

## 💻 Stack & Hardware

| Categoria | Tecnologia |
|-----------|-----------|
| **OS/Env** | WSL2 (Ubuntu), Python 3.10+ |
| **GPU** | NVIDIA RTX 4060 (8GB VRAM) + 64GB RAM |
| **Modelos Locais** | `qwen2.5:7b` (Ollama), `nomic-embed-text` |
| **Frameworks** | LangChain, CrewAI, FAISS, pyzotero |
| **APIs Externas** | arXiv, Semantic Scholar, Google Gemini (fallback) |

### ⚙️ Otimizações para Hardware Local
- Use modelos quantizados (`q4_K_M` ou `q5_K_M`) para caber na VRAM de 8GB.
- `OLLAMA_NUM_PARALLEL=1` e `OLLAMA_MAX_LOADED_MODELS=2` evitam sobrecarga.
- Embeddings rodam eficientemente em CPU; FAISS persiste em disco para reuso.
- Fallback para API cloud quando latência local for crítica ou VRAM saturar.

---

## 📁 Estrutura do Projeto

```
📦 agentes-ia/
├── agente_pesquisa.py          # Single-agent (LangChain + tools + FAISS)
├── agente_crewai.py            # Multi-agentes (CrewAI + roles + tasks)
├── faiss_knowledge/            # Memória vetorial persistente
├── revisao_literatura.md       # Saídas do agente simples
├── crew_*.md                   # Relatórios consolidados por tópico
├── .env                        # Variáveis de ambiente (API keys, Zotero)
└── README.md                   # Este arquivo
```

---

## ▶️ Como Executar

1. **Instale dependências**
   ```bash
   pip install langchain langchain-ollama langchain-google-genai crewai crewai-tools faiss-cpu pyzotero semanticscholar python-dotenv
   ```

2. **Configure o `.env`**
   ```env
   OLLAMA_HOST=http://localhost:11434
   GOOGLE_API_KEY=seu-token-aqui
   ZOTERO_API_KEY=seu-token-aqui
   ZOTERO_USER_ID=seu-id-numerico
   ```

3. **Inicie o Ollama**
   ```bash
   ollama serve
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```

4. **Rode os agentes**
   ```bash
   python agente_pesquisa.py    # Single-agent com memória
   python agente_crewai.py      # Multi-agentes com CrewAI
   ```

---

## 🎯 Próximos Passos (Roadmap)

- [ ] Agente de busca em bases brasileiras (SciELO, SBC, CAPES, BDTD)
- [ ] Validação automática de qualidade metodológica (checklist PRISMA adaptado)
- [ ] Interface web simples (Gradio/Streamlit) para interação humana no loop (`human-in-the-loop`)
- [ ] Exportação direta para LaTeX (`.tex`) e integração com Overleaf API
- [ ] Parallelização de tasks com `Process.hierarchical` no CrewAI

---

## 📚 Referências & Leitura Recomendada

- 📘 [LangChain Agents Docs](https://python.langchain.com/docs/modules/agents/)
- 📘 [CrewAI Documentation](https://docs.crewai.com/)
- 📘 [Ollama Official Site](https://ollama.com/)
- 📘 [Zotero Web API v3](https://www.zotero.org/support/dev/web_api/v3/start_here)
- 📄 [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- 📄 [FAISS: Facebook AI Similarity Search](https://github.com/facebookresearch/faiss)

---

> 💡 **Nota**: Este projeto foi construído iterativamente como material de estudo prático. Todos os códigos são modulares, documentados e prontos para adaptação a novos domínios (saúde, direito, engenharia, etc.). Sinta-se livre para forkar, modificar e estender.

Desenvolvido com foco em **consistência metodológica, reprodutibilidade e automação acadêmica**. 🤝🔬📚