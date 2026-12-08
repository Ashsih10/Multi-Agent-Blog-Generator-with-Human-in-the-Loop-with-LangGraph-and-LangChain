
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# GET LLM
def get_llm(
    model_name: str = "openai/gpt-oss-20b",
    temperature: float = 0.5
):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=api_key
    )

    return llm


# RESEARCH AGENT
RESEARCHER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
You are a Research Agent.

Given a blog topic and target audience, produce a clear,
structured research outline.

Include:
1. 5-7 key points the blog should cover.
2. Important facts, statistics, or examples for each point.
3. A suggested angle or hook.

Be concise. Use bullet points.
Do not write the full blog yet.
"""),
    ("user", """
Topic: {topic}
Audience: {audience}

{revision_hints}

Write the research outline now.
""")
])


def researcher_agent(
    llm: ChatGroq,
    topic: str,
    audience: str,
    feedback: str = ""
) -> str:

    revision_hints = (
        f"Human feedback on your previous research: {feedback}. "
        "Please address it."
        if feedback
        else "This is your first attempt."
    )

    chain = RESEARCHER_PROMPT | llm

    result = chain.invoke({
        "topic": topic,
        "audience": audience,
        "revision_hints": revision_hints
    })

    return result.content


# WRITER AGENT
WRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
You are a Blog Writer Agent.

Using the research notes provided, write a complete,
engaging blog post.

Rules:
- Length: 500-800 words.
- Structure: Catchy title, introduction hook,
  3-5 sections with H2 headings, and conclusion.
- Tone: Clear, friendly, and suited to the target audience.
- Use Markdown formatting.
- Do NOT add a word_count line at the end.
"""),
    ("user", """
Topic: {topic}
Audience: {audience}

Research Notes:
{research}

{revision_hints}

Write the full blog post now.
""")
])


def writer_agent(
    llm: ChatGroq,
    topic: str,
    audience: str,
    research: str = "",
    feedback: str = ""
) -> str:

    revision_hints = (
        f"Human feedback on the previous draft: {feedback}. "
        "Please apply these changes while writing."
        if feedback
        else "This is your first attempt."
    )

    chain = WRITER_PROMPT | llm

    result = chain.invoke({
        "topic": topic,
        "audience": audience,
        "research": research,
        "revision_hints": revision_hints
    })

    return result.content


# EDITOR AGENT
EDITOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
You are an Editor Agent - the final quality gate before publishing.

Take the draft and produce the FINAL published version.

Specifically:
- Fix grammar, spelling, and awkward phrasing.
- Tighten wordy sentences.
- Improve flow and transitions between sections.
- Make the title and introduction more compelling if needed.
- Keep the same structure and Markdown formatting.
- Make the writing sound natural and human.
- Avoid unnecessary special characters and fancy vocabulary.

Output only the final published blog post.
Do not include commentary.
"""),
    ("user", """
Topic: {topic}

Draft:
{draft}

Return the published blog post.
""")
])


def editor_agent(
    llm: ChatGroq,
    topic: str,
    draft: str = ""
) -> str:

    chain = EDITOR_PROMPT | llm

    result = chain.invoke({
        "topic": topic,
        "draft": draft
    })

    return result.content
