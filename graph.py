
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from typing import Literal

from state import BlogState
from agents import (
    get_llm,
    researcher_agent,
    writer_agent,
    editor_agent
)

MAX_REVISION = 3


# RESEARCHER NODE
def researcher_node(state: BlogState):
    """Generate or revise the research outline."""

    llm = get_llm()

    research_data = researcher_agent(
        llm=llm,
        topic=state.topic,
        audience=state.audience,
        feedback=state.research_feedback
    )

    return {
        "research": research_data,
        "research_feedback": ""
    }


# HUMAN REVIEW - RESEARCH
def human_review_research_node(state: BlogState):
    """Pause for human approval or feedback."""

    decision = interrupt({
        "stage": "research_review",
        "research": state.research,
        "instructions": (
            "Reply with 'approve' to continue to writing, "
            "or provide feedback to revise the research."
        )
    })

    if isinstance(decision, dict):
        action = decision.get("action", "approve").lower()
        feedback = decision.get("feedback", "")
    else:
        text = str(decision).strip()
        action = (
            "approve"
            if text.lower() in [
                "approve", "approved", "ok", "yes", "process"
            ]
            else "revise"
        )
        feedback = "" if action == "approve" else text

    return {
        "research_feedback": feedback
    }


# WRITER NODE
def writer_node(state: BlogState):
    """Generate or revise the complete blog draft."""

    llm = get_llm()

    draft_data = writer_agent(
        llm=llm,
        topic=state.topic,
        audience=state.audience,
        research=state.research,
        feedback=state.draft_feedback
    )

    return {
        "draft": draft_data,
        "draft_feedback": ""
    }


# HUMAN REVIEW - DRAFT
def human_review_draft_node(state: BlogState):
    """Pause for human approval or draft feedback."""

    decision = interrupt({
        "stage": "draft_review",
        "draft": state.draft,
        "instructions": (
            "Reply with 'approve' to send the draft to the editor, "
            "or provide feedback to revise the draft."
        )
    })

    if isinstance(decision, dict):
        action = decision.get("action", "approve").lower()
        feedback = decision.get("feedback", "")
    else:
        text = str(decision).strip()
        action = (
            "approve"
            if text.lower() in [
                "approve", "approved", "ok", "yes", "process"
            ]
            else "revise"
        )
        feedback = "" if action == "approve" else text

    updates = {
        "draft_feedback": feedback
    }

    if feedback:
        updates["revision_count"] = state.revision_count + 1

    return updates


# EDITOR NODE
def editor_node(state: BlogState):
    """Polish the draft and produce the final blog."""

    llm = get_llm()

    final = editor_agent(
        llm=llm,
        topic=state.topic,
        draft=state.draft
    )

    return {
        "final_blog": final
    }


# CONDITIONAL EDGES

def route_after_research_review(
    state: BlogState
) -> Literal["research", "writer"]:

    if state.research_feedback:
        return "research"

    return "writer"


def route_after_draft_review(
    state: BlogState
) -> Literal["writer", "edit"]:

    if (
        state.draft_feedback
        and state.revision_count < MAX_REVISION
    ):
        return "writer"

    return "edit"


# BUILD AND COMPILE GRAPH

def build_blog_graph():

    builder = StateGraph(BlogState)

    # Add nodes
    builder.add_node("research", researcher_node)
    builder.add_node("review_research", human_review_research_node)
    builder.add_node("writer", writer_node)
    builder.add_node("review_draft", human_review_draft_node)
    builder.add_node("edit", editor_node)

    # Add normal edges
    builder.add_edge(START, "research")
    builder.add_edge("research", "review_research")
    builder.add_edge("writer", "review_draft")
    builder.add_edge("edit", END)

    # Research review routing
    builder.add_conditional_edges(
        "review_research",
        route_after_research_review,
        {
            "research": "research",
            "writer": "writer"
        }
    )

    # Draft review routing
    builder.add_conditional_edges(
        "review_draft",
        route_after_draft_review,
        {
            "writer": "writer",
            "edit": "edit"
        }
    )

    # Compile
    graph = builder.compile(
        checkpointer=InMemorySaver()
    )

    return graph
