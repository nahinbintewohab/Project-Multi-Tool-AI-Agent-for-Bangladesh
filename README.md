## Multi-Tool AI Agent for Bangladesh

This project implements a LangChain-based AI agent that can answer questions about:

- **Institutional information of Bangladesh** (universities, colleges, government institutions)
- **Hospitals in Bangladesh**
- **Restaurants in Bangladesh**
- **General knowledge / policy / cultural context** via **web search**

The agent uses:

- **Three SQLite databases** (one per dataset)
- **Three database tools** (one per DB)
- **One web search tool** (Tavily)
- A **main agent** that routes user questions to the right tool(s) using LangChain.

### 1. Setup

1. **Create a virtual environment (recommended)**:

```bash
cd "c:\Users\RDZ - Nahin\Desktop\New folder"
python -m venv .venv
.venv\Scripts\activate
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

3. **Set environment variables** (create a `.env` file in the project root):

```bash
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

You can use any OpenAI-compatible model by changing the model name in `main_agent.py`.

### 2. Build the SQLite Databases

Run the database build script once to download the HuggingFace datasets and convert them to SQLite:

```bash
python scripts/build_databases.py
```

This will create:

- `data/institutions.db` (table: `institutions`)
- `data/hospitals.db` (table: `hospitals`)
- `data/restaurants.db` (table: `restaurants`)

### 3. Run the Main Agent

Start an interactive CLI session with the main agent:

```bash
python main_agent.py
```

Then try queries like:

- `List top 10 hospitals in Dhaka with bed capacity.`
- `Which universities in Bangladesh offer medical degrees?`
- `Find restaurants in Chattogram serving biryani.`
- `What is the healthcare policy of Bangladesh?`
- `How many government institutions are in Rajshahi?`

The agent will automatically decide whether to:

- Query the **hospitals**, **institutions**, or **restaurants** database, or
- Use **web search** for general knowledge.

### 4. Project Structure

```text
.
├── data/
│   ├── institutions.db
│   ├── hospitals.db
│   └── restaurants.db
├── scripts/
│   └── build_databases.py
├── src/
│   ├── db_tools.py
│   ├── web_search_tool.py
│   └── agent_factory.py
├── main_agent.py
├── requirements.txt
└── README.md
```

### 5. Optional: Google Colab

You can copy the logic from:

- `scripts/build_databases.py`
- `src/db_tools.py`
- `src/web_search_tool.py`
- `src/agent_factory.py`
- `main_agent.py`

into a single Colab notebook to run everything in the cloud. Make sure to:

- Install the same requirements with `pip`.
- Upload or mount the SQLite databases (or re-run the build step in Colab).
- Set `OPENAI_API_KEY` and `TAVILY_API_KEY` in the notebook environment.

