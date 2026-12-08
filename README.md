# Human-in-the-Loop Blog Generator

A multi-agent blog writing workflow built with **LangGraph**, **LangChain**, and **Groq**. Three specialised AI agents (Researcher, Writer, Editor) collaborate to produce a blog post, and a **human reviews and approves the work at two checkpoints** before anything is finalised.

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Workflow](#workflow)
4. [Project Structure](#project-structure)
5. [Tech Stack](#tech-stack)
6. [Getting Started](#getting-started)
7. [Usage](#usage)
8. [Core Components](#core-components)
9. [Configuration Reference](#configuration-reference)
10. [Known Limitations](#known-limitations)
11. [Possible Improvements](#possible-improvements)

---

## Overview

Fully automated content pipelines can drift off-topic or produce low-quality output with no chance for correction. This project keeps a **human in control**: the workflow pauses after the research stage and after the draft stage, shows the output to the reviewer, and waits for either an approval or written feedback. Feedback is injected back into the agent's prompt and the stage is re-run.

| Stage | Agent | Output | Human checkpoint |
|-------|-------|--------|------------------|
| 1 | Researcher | Structured research outline | Approve or send feedback |
| 2 | Writer | Full Markdown blog draft (500–800 words) | Approve or send feedback |
| 3 | Editor | Polished, final blog post | None (final output) |

---

## Key Features

| Feature | Description |
|---------|-------------|
| Multi-agent pipeline | Separate prompts and responsibilities for research, writing, and editing |
| Human-in-the-loop | Uses LangGraph's `interrupt()` to pause execution and wait for human input |
| Feedback loops | Reviewer feedback is passed back to the agent that produced the output |
| Revision cap | Draft revisions are limited to `MAX_REVISION = 3` to prevent endless loops |
| Resumable runs | `InMemorySaver` checkpointer plus `thread_id` lets each run pause and resume |
| Typed shared state | A Pydantic `BlogState` model holds all data passed between nodes |
| Fast inference | Uses Groq-hosted LLM (`openai/gpt-oss-20b` by default) |

---

## Workflow

```mermaid
flowchart TD
    A([START]) --> B[Researcher Node]
    B --> C{{Human Review: Research}}
    C -- feedback --> B
    C -- approve --> D[Writer Node]
    D --> E{{Human Review: Draft}}
    E -- feedback and revisions < 3 --> D
    E -- approve or limit reached --> F[Editor Node]
    F --> G([END: final_blog])
```

### Node Summary

| Node name | Function | Type | What it does |
|-----------|----------|------|--------------|
| `research` | `researcher_node` | LLM | Generates (or revises) the research outline |
| `review_research` | `human_review_research_node` | Human | Pauses via `interrupt()`; records approval or feedback |
| `writer` | `writer_node` | LLM | Generates (or revises) the blog draft |
| `review_draft` | `human_review_draft_node` | Human | Pauses via `interrupt()`; records approval or feedback and increments `revision_count` |
| `edit` | `editor_node` | LLM | Produces the final published version |

### Routing Rules

| After node | Condition | Next node |
|------------|-----------|-----------|
| `review_research` | `research_feedback` is not empty | `research` |
| `review_research` | `research_feedback` is empty | `writer` |
| `review_draft` | `draft_feedback` is not empty **and** `revision_count < 3` | `writer` |
| `review_draft` | Otherwise (approved, or revision limit reached) | `edit` |

---

## Project Structure

```
Human-in-the-loop blog generator/
├── agents.py          # LLM factory, prompts, and the three agent functions
├── graph.py           # LangGraph nodes, routing logic, and graph builder
├── state.py           # Pydantic BlogState (shared workflow state)
├── blog.ipynb         # Demo notebook showing approve and revise flows
├── requirements.txt   # Python dependencies
├── .env.example       # Template for environment variables
├── .gitignore         # Ignores .env, caches, venvs, IDE files, etc.
└── .gitattributes     # Git attribute settings
```

| File | Purpose |
|------|---------|
| `agents.py` | Defines `get_llm()`, the three `ChatPromptTemplate` prompts, and `researcher_agent`, `writer_agent`, `editor_agent` |
| `graph.py` | Defines every graph node, the two routing functions, and `build_blog_graph()` |
| `state.py` | Defines the `BlogState` model used by all nodes |
| `blog.ipynb` | End-to-end examples: one run with approvals only, one run with feedback at both stages |
| `.env.example` | Shows that `GROQ_API_KEY` is required |

---

## Tech Stack

| Technology | Role |
|------------|------|
| Python 3.12 | Runtime (bytecode in the repo was compiled with 3.12) |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | Graph orchestration, checkpointing, `interrupt` / `Command` |
| [LangChain Core](https://python.langchain.com/) | Prompt templates and chain composition (`prompt \| llm`) |
| [langchain-groq](https://python.langchain.com/docs/integrations/chat/groq/) | `ChatGroq` integration |
| Groq API | LLM inference |
| Pydantic | Typed state model |
| python-dotenv | Loads environment variables from `.env` |

---

## Getting Started

### Prerequisites

- Python 3.10 or newer (3.12 recommended)
- A free [Groq API key](https://console.groq.com/keys)
- Jupyter (for running `blog.ipynb`), e.g. `pip install jupyter`

### Installation

```bash
# 1. Clone or unzip the project and enter the folder
cd "Human-in-the-loop blog generator"

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Environment Setup

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY="your-real-groq-api-key"
```

> `.env` is already listed in `.gitignore`, so your key will not be committed.

---

## Usage

The workflow is driven by three LangGraph calls: **start**, **inspect the pause**, and **resume**.

### 1. Build the graph and start a run

```python
from dotenv import load_dotenv
load_dotenv()

from graph import build_blog_graph
from langgraph.types import Command

graph = build_blog_graph()
config = {"configurable": {"thread_id": "blog_001"}}   # unique per run

graph.invoke(
    {
        "topic": "What is MCP (Model Context Protocol)?",
        "audience": "AI and agentic AI developers"
    },
    config=config
)
```

### 2. Inspect what the workflow is asking you to review

```python
snap = graph.get_state(config)
payload = snap.interrupts[0].value

print(payload["stage"])         # "research_review" or "draft_review"
print(payload.get("research"))  # present at the research stage
print(payload.get("draft"))     # present at the draft stage
```

### 3. Resume with a decision

**Approve:**

```python
graph.invoke(Command(resume={"action": "approve", "feedback": ""}), config=config)
```

**Request changes:**

```python
graph.invoke(
    Command(resume={
        "action": "revise",
        "feedback": "Add more practical coding examples."
    }),
    config=config
)
```

Repeat steps 2 and 3 for each checkpoint. After the draft is approved, the final result is returned:

```python
result = graph.invoke(Command(resume={"action": "approve", "feedback": ""}), config=config)
print(result["final_blog"])
```

### Accepted Resume Values

The review nodes accept either a dictionary or a plain string.

| Input type | Example | Interpreted as |
|------------|---------|----------------|
| `dict` | `{"action": "approve", "feedback": ""}` | Approve |
| `dict` | `{"action": "revise", "feedback": "Make it shorter"}` | Revise with the given feedback |
| `str` | `"approve"`, `"approved"`, `"ok"`, `"yes"`, `"process"` | Approve |
| `str` | Any other text, e.g. `"Add more examples"` | Revise, text is used as feedback |

### Using the Notebook

Open `blog.ipynb` and run the cells in order. It contains two demos:

| Thread ID | Scenario |
|-----------|----------|
| `blog_001` | Happy path: approve research, approve draft, get the final blog |
| `blog_002` | Feedback path: revise research, approve, revise draft, approve, get the final blog |

Always use a **new `thread_id`** for each new blog; reusing one continues the old checkpointed run.

---

## Core Components

### Shared State (`state.py`)

| Field | Type | Default | Set by | Purpose |
|-------|------|---------|--------|---------|
| `topic` | `str` | `""` | User | Blog topic |
| `audience` | `str` | `"general reader"` | User | Target readers |
| `research` | `str` | `""` | Researcher | Research outline |
| `research_feedback` | `str` | `""` | Human review | Feedback for the researcher; empty means approved |
| `draft` | `str` | `""` | Writer | Blog draft |
| `draft_feedback` | `str` | `""` | Human review | Feedback for the writer; empty means approved |
| `final_blog` | `str` | `""` | Editor | Final published blog post |
| `revision_count` | `int` | `0` | Draft review | Number of draft revisions requested |

### Agents (`agents.py`)

| Agent | Prompt behaviour | Inputs | Output |
|-------|------------------|--------|--------|
| Researcher | Produces 5–7 key points, supporting facts or examples, and a hook, in bullet form. Does not write the blog. | `topic`, `audience`, optional `feedback` | Research outline |
| Writer | Writes 500–800 words in Markdown with a title, intro hook, 3–5 H2 sections, and a conclusion. | `topic`, `audience`, `research`, optional `feedback` | Blog draft |
| Editor | Fixes grammar, tightens sentences, improves flow, keeps structure, and makes it sound natural. Outputs only the final post. | `topic`, `draft` | Final blog |

When feedback exists, the Researcher and Writer prompts receive a line such as *"Human feedback on the previous draft: ... Please apply these changes."*; otherwise they receive *"This is your first attempt."*

### Graph (`graph.py`)

| Element | Details |
|---------|---------|
| Graph type | `StateGraph(BlogState)` |
| Checkpointer | `InMemorySaver()` (state lives only in the running process) |
| Human pause | `interrupt({...})` payload with `stage`, content, and `instructions` |
| Resume | `Command(resume=...)` |
| Revision limit | `MAX_REVISION = 3` (applies to draft revisions only) |

---

## Configuration Reference

| Setting | Location | Default | Description |
|---------|----------|---------|-------------|
| `GROQ_API_KEY` | `.env` | none (required) | Groq API credential; a `ValueError` is raised if missing |
| `model_name` | `get_llm()` in `agents.py` | `openai/gpt-oss-20b` | Groq model used by all agents |
| `temperature` | `get_llm()` in `agents.py` | `0.5` | Sampling temperature |
| `MAX_REVISION` | `graph.py` | `3` | Maximum number of draft revision rounds |
| Word count / structure | `WRITER_PROMPT` | 500–800 words | Edit the prompt to change blog length or format |
| `thread_id` | `config` passed to `invoke` | user-defined | Identifies a single checkpointed run |

---

## Known Limitations

| Limitation | Details |
|------------|---------|
| Volatile memory | `InMemorySaver` loses all paused runs when the process or notebook kernel restarts |
| Uncapped research loop | Only draft revisions are limited; research feedback can loop indefinitely |
| Silent forced approval | When `MAX_REVISION` is reached, the latest draft goes to the editor even if feedback was still given, with no message to the reviewer |
| Empty feedback treated as approval | `{"action": "revise", "feedback": ""}` results in no feedback, so it is routed as an approval |
| No real research | The Researcher relies on the model's own knowledge; there is no web search, so facts and statistics may be inaccurate or outdated |
| Single model for all roles | All three agents share the same model and temperature |
| Possible empty drafts | In the demo notebook, a strongly constraining revision request (maximum 100 words, no code) produced an empty draft preview before the editor still returned a post; check drafts before approving |
| Not packaged for production | No tests, CLI, or UI; interaction is via Python or the notebook |

---

## Possible Improvements

| Idea | Benefit |
|------|---------|
| Persistent checkpointer (SQLite or Postgres) | Resume runs after restarts |
| Web search tool for the Researcher | Grounded, citable facts |
| Streamlit or Gradio front end | Friendlier review experience than the notebook |
| Per-agent model and temperature settings | Better quality and cost control |
| Cap on research revisions and clear messaging at the limit | More predictable behaviour |
| Human review step for the editor output | Full control up to publication |
| Unit tests for routing functions | Safer refactoring |
| Export to `.md` or CMS publishing | Streamlined delivery |

---

## Repository Notes

- `.env` and `__pycache__/` are excluded via `.gitignore`.
- Never commit a real `GROQ_API_KEY`; use `.env.example` as the template only.
