# GEN-AI Learning — LangChain from Zero to Agents

A hands-on, three-part learning repository that walks through building Generative-AI
applications with **[LangChain](https://python.langchain.com/) v1.x** and the
**Mistral AI** models.

Each part is a **self-contained Python project** with its own virtual environment and
dependency file. They build on each other:

| Part | Theme | What you build |
|------|-------|----------------|
| **[part-1](part-1/)** | LangChain fundamentals | Chat models, a terminal chatbot, a Streamlit chat UI, prompt templates, structured (Pydantic) output |
| **[part-2](part-2/)** | Retrieval-Augmented Generation (RAG) | Document loaders, text splitters, embeddings, a Chroma vector store, and a working "chat with your PDF" system |
| **[part-3](part-3/)** | Chains, Tools & Agents | LCEL runnables (sequential / parallel / passthrough), custom tools, manual tool-calling, and a full weather + news agent |

> **Who this is for:** anyone learning Generative AI who wants runnable, minimal
> examples rather than a framework. Every file is small and does exactly one thing.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Prerequisites](#prerequisites)
3. [API Keys](#api-keys)
4. [Repository Structure](#repository-structure)
5. [Part 1 — LangChain Fundamentals](#part-1--langchain-fundamentals)
6. [Part 2 — RAG (Retrieval-Augmented Generation)](#part-2--rag-retrieval-augmented-generation)
7. [Part 3 — Chains, Tools & Agents](#part-3--chains-tools--agents)
8. [Concept Cheat Sheet](#concept-cheat-sheet)
9. [Troubleshooting](#troubleshooting)
10. [Known Gaps / TODO](#known-gaps--todo)
11. [Git Notes](#git-notes)

---

## Quick Start

The fastest path to a running example (about 2 minutes):

```powershell
# 1. Go to part-1
cd "part-1"

# 2. Create the environment and install dependencies
uv venv
uv pip install -r requirements.txt

# 3. Add your key
copy ..\.env.example .env
#    then open .env and paste your real MISTRAL_API_KEY

# 4. Run your first script
uv run python chatmodels\chat.py
```

You should see a paragraph about machine learning printed to the terminal.

<details>
<summary>Same steps without <code>uv</code> (plain pip / venv)</summary>

```powershell
cd "part-1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy ..\.env.example .env
python chatmodels\chat.py
```

</details>

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| **Python** | **3.14+** | `part-2` and `part-3` declare `requires-python = ">=3.14"`. All three environments here were built with CPython **3.14.5**. |
| **uv** | 0.11+ | Recommended package manager — [install guide](https://docs.astral.sh/uv/getting-started/installation/). All three `.venv` folders were created with `uv 0.11.13`. |
| **Git** | any | Optional, but see [Git Notes](#git-notes). |
| **A Mistral AI key** | — | Free tier is enough for everything here. |

> **⚠️ Read this before using plain `pip`/`venv`.** Your system Python is very likely
> older than 3.14 (this machine's is 3.11.9). `python -m venv .venv` uses that system
> Python, so `uv sync` in **part-2** and **part-3** will fail with a
> `requires-python = ">=3.14"` error.
>
> **`uv` solves this for you** — it downloads and manages CPython 3.14 itself, no
> manual Python install needed. That is why it's the recommended path.
>
> If you must use pip, either install Python 3.14 yourself, or let uv provide it:
> ```powershell
> uv python install 3.14
> uv venv --python 3.14
> ```
>
> `part-1` is more forgiving — it has no `requires-python` pin and works on older
> Python versions.

> **Why `uv`?** It creates the virtual environment *and* resolves dependencies from
> the committed `uv.lock`, so you get byte-identical package versions. `pip` works
> too — you just lose the exact-version guarantee.

---

## API Keys

Every part reads its keys from a `.env` file placed **in that part's own folder**,
loaded by `python-dotenv`'s `load_dotenv()`.

### Step 1 — copy the template

```powershell
copy .env.example part-1\.env
copy .env.example part-2\.env
copy .env.example part-3\.env
```

### Step 2 — fill in what you need

| Variable | Required? | Used by | Where to get it |
|----------|-----------|---------|-----------------|
| `MISTRAL_API_KEY` | **Yes** | Nearly every script in all three parts (chat model `mistral-small-2506`, embeddings `mistral-embed`) | [console.mistral.ai](https://console.mistral.ai/api-keys) |
| `TAVILY_API_KEY` | part-3 only | `tool/newsSummarizer.py`, `agent/agent.py` (`getNews`) | [app.tavily.com](https://app.tavily.com) |
| `OPENWEATHER_API_KEY` | part-3 only | `agent/agent.py` (`getWeather`) | [openweathermap.org](https://home.openweathermap.org/api_keys) |
| `HUGGINGFACEHUB_API_TOKEN` | part-1 only | `chatmodels/huggingface.py` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `GROQ_API_KEY` | No | *Currently unused* — kept so you can swap `init_chat_model(...)` to a Groq model | [console.groq.com](https://console.groq.com/keys) |
| `GOOGLE_API_KEY` | No | *Currently unused* — kept so you can swap to Gemini | [aistudio.google.com](https://aistudio.google.com/app/apikey) |

> ⚠️ **Security:** the real `.env` files are ignored by [.gitignore](.gitignore) and
> must never be committed. If a key is ever pushed to a public remote, **revoke and
> regenerate it immediately** — deleting the commit is not enough.

---

## Repository Structure

```
GEN-AI learning/
│
├── .gitignore              # Root ignore rules covering all three parts
├── .env.example            # Template for API keys — copy into each part as .env
├── README.md               # ← you are here
│
├── part-1/                 # ── FUNDAMENTALS ──────────────────────────────
│   ├── .env                # (ignored) your keys
│   ├── requirements.txt    # pip-style dependency list
│   ├── test.py             # Sanity check: prints the installed LangChain version
│   ├── chatmodels/
│   │   ├── chat.py         # Simplest possible LLM call
│   │   ├── chatBoat.py     # Terminal chatbot with conversation memory
│   │   ├── huggingface.py  # Same idea, but via a HuggingFace endpoint
│   │   └── uiChatBoat.py   # The chatbot as a Streamlit web app
│   ├── promptTemplate/
│   │   ├── promptTemplate.py    # ChatPromptTemplate → free-text movie report
│   │   └── structureOutput.py   # PydanticOutputParser → typed Movie object
│   └── embeddingmodels/
│       └── embedding.py    # (empty placeholder — see Known Gaps)
│
├── part-2/                 # ── RAG ───────────────────────────────────────
│   ├── .env                # (ignored) your keys
│   ├── pyproject.toml      # uv/PEP-621 dependency spec
│   ├── uv.lock             # Exact pinned versions (committed on purpose)
│   ├── .python-version     # 3.14
│   ├── createDatabase.py   # STEP 1 — Ingest PDF → chunks → embeddings → Chroma
│   ├── main.py             # STEP 2 — Ask questions against the stored PDF
│   ├── interviewQuestion   # Self-study questions (plain text, no extension)
│   ├── chroma_langchain_db/    # (ignored) generated vector store
│   ├── document loaders/
│   │   ├── Agentic_AI.pdf      # sample source document
│   │   ├── deepLearning.pdf    # sample source document
│   │   ├── microservices.pdf   # ← the PDF main.py answers questions about
│   │   ├── notes.txt           # sample text (AI/ML/DL study notes)
│   │   ├── notes2.txt          # tiny text file for the splitter demo
│   │   ├── pdf.py              # PyPDFLoader — count pages
│   │   ├── test.py             # TextLoader + LLM summarisation
│   │   ├── text-splitter.py    # CharacterTextSplitter demo
│   │   └── token-splitter.py   # TokenTextSplitter demo
│   ├── vector/
│   │   └── db.py           # Chroma basics: add → similarity_search → retriever
│   └── retrievers/
│       ├── mmr.py          # Similarity search vs MMR, side by side
│       ├── multiquery.py   # MultiQueryRetriever (LLM rewrites your question)
│       └── arixv.py        # ArxivRetriever — pull real research papers
│
└── part-3/                 # ── CHAINS, TOOLS & AGENTS ────────────────────
    ├── .env                # (ignored) your keys
    ├── pyproject.toml      # uv/PEP-621 dependency spec
    ├── uv.lock             # Exact pinned versions
    ├── runnable/
    │   ├── sequencerunnable.py     # prompt | model | parser  (LCEL basics)
    │   ├── parallelrunnable.py     # RunnableParallel + RunnableLambda
    │   └── runnablepassthrough.py  # RunnablePassthrough — keep + transform
    ├── tool/
    │   ├── owntool.py          # Build a tool with the @tool decorator
    │   ├── toolcalling.py      # bind_tools + a manual tool-call loop
    │   └── newsSummarizer.py   # Tavily search → LLM bullet-point summary
    └── agent/
        └── agent.py        # Full agent: weather + news tools, chat loop
```

---

## Part 1 — LangChain Fundamentals

**Goal:** understand how to talk to an LLM, keep a conversation going, shape the
prompt, and force the answer into a typed structure.

### Setup

```powershell
cd "part-1"
uv venv
uv pip install -r requirements.txt
copy ..\.env.example .env      # then paste your MISTRAL_API_KEY
```

### Files, in the order you should read them

| # | File | What it teaches | Run it |
|---|------|-----------------|--------|
| 1 | [test.py](part-1/test.py) | Confirms LangChain is installed and prints its version | `uv run python test.py` |
| 2 | [chatmodels/chat.py](part-1/chatmodels/chat.py) | The minimal LLM call: `init_chat_model(...)` → `.invoke(prompt)` → `.content` | `uv run python chatmodels\chat.py` |
| 3 | [chatmodels/chatBoat.py](part-1/chatmodels/chatBoat.py) | **Conversation memory.** Keeps a `messages` list of `SystemMessage` / `HumanMessage` / `AIMessage` and re-sends the whole history each turn — that is what makes the bot "remember". Type `stop` to quit. | `uv run python chatmodels\chatBoat.py` |
| 4 | [chatmodels/uiChatBoat.py](part-1/chatmodels/uiChatBoat.py) | The same chatbot as a **web app**. Shows `st.session_state` for history, `@st.cache_resource` so the model is built once, and `st.chat_message` / `st.chat_input` for the UI. | `uv run streamlit run chatmodels\uiChatBoat.py` |
| 5 | [chatmodels/huggingface.py](part-1/chatmodels/huggingface.py) | Swapping providers: `HuggingFaceEndpoint` + `ChatHuggingFace` running DeepSeek-R1. Needs `HUGGINGFACEHUB_API_TOKEN`. | `uv run python chatmodels\huggingface.py` |
| 6 | [promptTemplate/promptTemplate.py](part-1/promptTemplate/promptTemplate.py) | **Prompt engineering.** A reusable `ChatPromptTemplate` with a detailed system role that turns a loose paragraph about a movie into a structured report. Paste any movie description when prompted. | `uv run python promptTemplate\promptTemplate.py` |
| 7 | [promptTemplate/structureOutput.py](part-1/promptTemplate/structureOutput.py) | **Structured output.** Defines a Pydantic `Movie` model, injects `parser.get_format_instructions()` into the prompt, then `parser.parse(...)` returns a real Python object instead of a string — the key to using LLM output in code. | `uv run python promptTemplate\structureOutput.py` |

### Key takeaway

```python
# Free text — you get a string you must parse yourself
response = model.invoke(prompt)
print(response.content)          # "The movie Inception, released in 2010..."

# Structured — you get a typed object with real fields
movie = parser.parse(response.content)
print(movie.release_year)        # 2010  (an int)
```

---

## Part 2 — RAG (Retrieval-Augmented Generation)

**Goal:** make an LLM answer questions about **your own documents**, which it was
never trained on.

### The RAG pipeline

```
                    ── INDEXING (run once) ──
   PDF file  →  Loader  →  Text Splitter  →  Embedding Model  →  Chroma DB
 microservices    PyPDF     1000 chars,        mistral-embed      (on disk)
     .pdf                  200 overlap

                    ── QUERYING (every question) ──
  Your question  →  Embed  →  MMR retrieval  →  top 4 chunks
                                                      ↓
                          Prompt = system rules + chunks + question
                                                      ↓
                                       mistral-small-2506  →  Answer
```

**Why chunking?** An LLM has a limited context window and embeddings work best on
focused passages. Splitting into ~1000-character chunks with a 200-character overlap
keeps each chunk semantically coherent while making sure a sentence cut at a boundary
still appears whole in the neighbouring chunk.

**Why MMR (Maximal Marginal Relevance)?** Plain similarity search often returns four
near-identical chunks. MMR fetches a wider candidate pool (`fetch_k=10`) then picks
`k=4` that are relevant *and* different from each other. `lambda_mult=0.5` balances
the two (1.0 = pure relevance, 0.0 = pure diversity).

### Setup

```powershell
cd "part-2"
uv sync                        # reads pyproject.toml + uv.lock
copy ..\.env.example .env      # then paste your MISTRAL_API_KEY
```

### Running the RAG system

> **Important:** run every part-2 script **from the `part-2` folder**. The file paths
> inside them (e.g. `"document loaders/microservices.pdf"`) are relative to it.

```powershell
# STEP 1 — build the vector store (do this ONCE; takes a minute)
uv run python createDatabase.py

# STEP 2 — ask questions about microservices.pdf
uv run python main.py
#   You : What is a microservice?
#   You : 0        ← type 0 to exit
```

If the answer isn't in the document, the system deliberately replies
*"I could not find the answer in the document."* — that guardrail lives in the system
prompt in [main.py](part-2/main.py) and is what stops the model from hallucinating.

### Supporting demos

| File | What it teaches | Run it |
|------|-----------------|--------|
| [document loaders/pdf.py](part-2/document%20loaders/pdf.py) | `PyPDFLoader` returns **one Document per page** — prints the page count | `uv run python "document loaders\pdf.py"` |
| [document loaders/test.py](part-2/document%20loaders/test.py) | `TextLoader` + a prompt template to summarise `notes.txt` | `uv run python "document loaders\test.py"` |
| [document loaders/text-splitter.py](part-2/document%20loaders/text-splitter.py) | `CharacterTextSplitter` with a deliberately tiny `chunk_size=10` so you can *see* how chunking and overlap behave | `uv run python "document loaders\text-splitter.py"` |
| [document loaders/token-splitter.py](part-2/document%20loaders/token-splitter.py) | `TokenTextSplitter` — splits by **tokens** (what the model actually counts) instead of characters | `uv run python "document loaders\token-splitter.py"` |
| [vector/db.py](part-2/vector/db.py) | Chroma end-to-end on 3 tiny documents: `add_documents` → `similarity_search` → `as_retriever` | `uv run python vector\db.py` |
| [retrievers/mmr.py](part-2/retrievers/mmr.py) | Runs the **same query** through similarity search and MMR so you can compare the results directly. Uses an in-memory store (nothing written to disk). | `uv run python retrievers\mmr.py` |
| [retrievers/multiquery.py](part-2/retrievers/multiquery.py) | `MultiQueryRetriever` — the LLM rewrites your question several ways and merges the results, catching documents that a single phrasing would miss | `uv run python retrievers\multiquery.py` |
| [retrievers/arixv.py](part-2/retrievers/arixv.py) | `ArxivRetriever` — retrieval from a live external source instead of a local store. **No API key needed.** | `uv run python retrievers\arixv.py` |
| [interviewQuestion](part-2/interviewQuestion) | Three self-study questions to check your understanding | — |

> ⚠️ **Two gotchas with the persisted store**
> 1. `createDatabase.py` **appends** every time you run it. Running it twice puts
>    duplicate chunks in the database. To start clean, delete the
>    `chroma_langchain_db/` folder first.
> 2. `vector/db.py` writes its 3 sample documents into the **same collection**
>    (`example_collection`) that `main.py` reads from. Run it and your RAG answers
>    will start mixing in "Pandas is used for data analysis". Delete
>    `chroma_langchain_db/` and re-run `createDatabase.py` to reset.

---

## Part 3 — Chains, Tools & Agents

**Goal:** compose multi-step pipelines with LCEL, give the model real capabilities via
tools, and let it decide for itself which tool to call.

### Setup

```powershell
cd "part-3"
uv sync
copy ..\.env.example .env      # MISTRAL_API_KEY + TAVILY_API_KEY + OPENWEATHER_API_KEY
```

### 3a. Runnables — the LCEL pipe operator

LangChain Expression Language lets you compose components with `|`, exactly like a
Unix pipe. Anything on either side is a *Runnable*.

| File | Pattern | What it teaches |
|------|---------|-----------------|
| [runnable/sequencerunnable.py](part-3/runnable/sequencerunnable.py) | `prompt \| model \| parser` | The basic chain. The commented-out block at the bottom shows the **same result written manually** (`format_messages` → `invoke` → `parse`) so you can see exactly what the pipe saves you. |
| [runnable/parallelrunnable.py](part-3/runnable/parallelrunnable.py) | `RunnableParallel` | Runs a *short* explanation and a *long* explanation **at the same time** on different topics, returning a dict `{"short": ..., "long": ...}`. `RunnableLambda` picks the right slice of input for each branch. |
| [runnable/runnablepassthrough.py](part-3/runnable/runnablepassthrough.py) | `RunnablePassthrough` | Generates code, then in one parallel step **keeps the code unchanged** (`RunnablePassthrough`) while a second branch explains it. Result: `{"code": ..., "explain": ...}`. This is how you carry a value forward instead of losing it. |

```powershell
uv run python runnable\sequencerunnable.py
uv run python runnable\parallelrunnable.py
uv run python runnable\runnablepassthrough.py
```

### 3b. Tools — giving the model real abilities

| File | What it teaches | Run it |
|------|-----------------|--------|
| [tool/owntool.py](part-3/tool/owntool.py) | Anatomy of a tool. The `@tool` decorator turns a plain function into one — the **type hints** become the argument schema and the **docstring** becomes the description the LLM reads to decide when to call it. Prints `.name`, `.description` and `.args`. No API key needed. | `uv run python tool\owntool.py` |
| [tool/toolcalling.py](part-3/tool/toolcalling.py) | The **manual tool-calling loop**, written out step by step: `bind_tools` → model returns `tool_calls` → you execute the tool → append the `ToolMessage` → invoke again for the final answer. Try asking *"how many characters are in the word elephant?"* | `uv run python tool\toolcalling.py` |
| [tool/newsSummarizer.py](part-3/tool/newsSummarizer.py) | A prebuilt tool (`TavilySearchResults`) feeding a summarisation chain — live web data into an LLM. Needs `TAVILY_API_KEY`. | `uv run python tool\newsSummarizer.py` |

### 3c. The agent — the model drives

[agent/agent.py](part-3/agent/agent.py) is where everything comes together. Two custom
tools are defined:

- **`getWeather(location)`** — calls the OpenWeatherMap REST API and returns
  temperature + description.
- **`getNews(city)`** — calls Tavily filtered to `topic="news"`, `time_range="day"`,
  and formats the top 3 articles.

Both are handed to `create_agent(model, tools=[...], system_prompt=...)`. From then on
**you no longer decide which tool runs** — the model reads each question, picks the
tool (or both, or neither), calls it, reads the result, and writes the answer.

```powershell
uv run python agent\agent.py

# You : what's the weather in Delhi?          → calls getWeather
# You : any news about bangalore today?       → calls getNews
# You : weather and news for Mumbai           → calls BOTH
# You : exit                                  → quit
```

The commented-out block at the bottom of the file shows **the same agent written by
hand** — a `while response.tool_calls` loop with a `max_turns` guard. Read it to
understand what `create_agent` is doing internally.

### The progression in one line

```
chain      = YOU decide the steps, in a fixed order
tool       = the model can DO something beyond generating text
agent      = the MODEL decides which steps to take, and in what order
```

---

## Concept Cheat Sheet

| Term | Plain-English meaning | Where to see it |
|------|----------------------|-----------------|
| **Chat model** | The LLM itself, talking in messages rather than raw text | `part-1/chatmodels/chat.py` |
| **System / Human / AI message** | The three speaker roles. System sets the persona, Human is you, AI is the reply | `part-1/chatmodels/chatBoat.py` |
| **Prompt template** | A reusable prompt with `{placeholders}` filled in at runtime | `part-1/promptTemplate/promptTemplate.py` |
| **Output parser** | Converts the model's text into a Python object (`StrOutputParser`, `PydanticOutputParser`) | `part-1/promptTemplate/structureOutput.py` |
| **Document loader** | Reads a file (PDF, txt, web page) into LangChain `Document` objects with metadata | `part-2/document loaders/pdf.py` |
| **Text splitter** | Cuts long documents into overlapping chunks that fit a context window | `part-2/document loaders/text-splitter.py` |
| **Embedding** | Turns text into a vector of numbers so similar meanings sit close together | `part-2/main.py` |
| **Vector store** | A database that searches by meaning instead of keywords (here: Chroma) | `part-2/vector/db.py` |
| **Retriever** | The component that fetches the most relevant chunks for a query | `part-2/retrievers/` |
| **MMR** | Retrieval that balances relevance against diversity, avoiding duplicate chunks | `part-2/retrievers/mmr.py` |
| **RAG** | Retrieve relevant chunks, stuff them into the prompt, then answer — grounding the LLM in your data | `part-2/main.py` |
| **Runnable / LCEL** | Composable pieces joined with `\|` into a pipeline | `part-3/runnable/` |
| **Tool** | A Python function the model is allowed to call | `part-3/tool/owntool.py` |
| **Tool calling** | The model replies with "call `getWeather('Delhi')`" instead of text; your code runs it and sends the result back | `part-3/tool/toolcalling.py` |
| **Agent** | A loop that lets the model call tools repeatedly until it can answer | `part-3/agent/agent.py` |

---

## Troubleshooting

| Symptom | Cause & fix |
|---------|-------------|
| `ValidationError: MISTRAL_API_KEY` / `401 Unauthorized` | No `.env` in the folder you're running from, or the key is wrong. Each part needs **its own** `.env`. |
| `FileNotFoundError: 'document loaders/microservices.pdf'` | You ran the script from the wrong directory. `cd part-2` first — the paths are relative to the part root. |
| `I could not find the answer in the document.` for everything | You skipped **step 1**. Run `python createDatabase.py` before `main.py`. |
| RAG answers mention Pandas / neural networks out of nowhere | `vector/db.py` polluted the shared collection. Delete `chroma_langchain_db/` and re-run `createDatabase.py`. |
| Duplicate or repeated chunks in answers | `createDatabase.py` was run more than once. Delete `chroma_langchain_db/` and run it once. |
| `ModuleNotFoundError: langchain_classic` | `retrievers/multiquery.py` needs a package that isn't in `pyproject.toml`. Run `uv add langchain-classic`. |
| `ModuleNotFoundError: arxiv` | `retrievers/arixv.py` needs it. Run `uv add arxiv`. |
| `ModuleNotFoundError: rich` / `requests` (part-3) | Used by `agent.py` and `toolcalling.py` but missing from part-3's `pyproject.toml`. Run `uv add rich requests`. |
| `429 Too Many Requests` from Mistral | Free-tier rate limit. Wait a few seconds between runs, or reduce the number of documents you embed. |
| Protobuf / Chroma crash on Windows | Already handled — the scripts set `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` **before** importing Chroma. Keep that line at the very top if you write new files. |
| Streamlit app doesn't reload / model rebuilds constantly | `@st.cache_resource` on `load_model()` prevents this. Don't remove it. |
| `Error: could not get weather for '<city>'` | Missing or invalid `OPENWEATHER_API_KEY`, or a misspelled city. New OpenWeather keys can take ~10 minutes to activate. |

---

## Known Gaps / TODO

Honest list of what is incomplete, so you're not surprised:

- **[part-1/embeddingmodels/embedding.py](part-1/embeddingmodels/embedding.py) is
  empty** — a placeholder. Embeddings are actually covered in part-2.
- **Missing dependencies.** `rich` and `requests` are imported in part-3 but absent
  from its `pyproject.toml`; `langchain-classic` and `arxiv` are imported in part-2
  but absent from its. They happen to be present in the local `.venv` folders, so a
  fresh `uv sync` on another machine will fail until they are added.
- **Unused dependencies.** part-2's `pyproject.toml` lists `fastapi`, `uvicorn`,
  `langchain-openai` and `openai`, but no script uses them yet.
- **Deprecated imports.** `retrievers/multiquery.py` uses
  `langchain_community.vectorstores.Chroma` and `tool/newsSummarizer.py` uses
  `langchain_community.tools.tavily_search.TavilySearchResults`. Both still work but
  emit deprecation warnings — prefer `langchain_chroma.Chroma` and
  `langchain_tavily.TavilySearch`.
- **`part-2/README.md` is empty** — this root README covers it instead.
- **No automated tests.** `test.py` files are scratch scripts, not a test suite.

---

## Git Notes

The root folder is **not** a git repository, but `part-2/` and `part-3/` each contain
their own `.git/` folder (both empty — no commits, no remotes).

If you want one repository for everything:

```powershell
# From the project root. Safe: neither nested repo has any commits to lose.
Remove-Item -Recurse -Force part-2\.git, part-3\.git

git init
git add .
git status              # <-- CHECK: no .env, no .venv, no chroma_langchain_db
git commit -m "Initial commit: LangChain learning parts 1-3"
```

**Always run `git status` before your first commit** and confirm that no `.env` file
appears. The root [.gitignore](.gitignore) is written to prevent it, but a key leaked
to a public remote must be revoked, not just deleted.

### What is committed vs ignored

| Committed ✅ | Ignored ❌ |
|-------------|-----------|
| All `.py` source files | `.env` (real API keys) |
| `requirements.txt`, `pyproject.toml`, `uv.lock` | `.venv/` (rebuildable — **~1.25 GB** across the three parts: 378 MB + 726 MB + 145 MB) |
| Sample PDFs and `.txt` files in `part-2/document loaders/` | `chroma_langchain_db/` (generated from the PDFs) |
| `.env.example`, `.gitignore`, `README.md` | `__pycache__/`, `*.pyc`, IDE and OS files |

---

## Suggested Learning Path

```
part-1  chat.py → chatBoat.py → uiChatBoat.py → promptTemplate.py → structureOutput.py
   ↓
part-2  pdf.py → text-splitter.py → vector/db.py → createDatabase.py → main.py → retrievers/
   ↓
part-3  sequencerunnable.py → parallelrunnable.py → runnablepassthrough.py
        → owntool.py → toolcalling.py → newsSummarizer.py → agent.py
```

Work top to bottom. Each file assumes you understand the one before it.
