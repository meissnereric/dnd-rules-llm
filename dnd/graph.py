# --- LangGraph (minimal) ---------------------------------------
from langgraph.graph import StateGraph, END
from typing import TypedDict
from dnd.utils.utils import get_llm
from dnd.embed import embedder
from dnd.qdrant import qdrant

from dnd.prompts import DRAFT_PROMPT, RULES_CHECK_PROMPT

class PlayState(TypedDict, total=False):
    session_id: str
    query: str
    context: str
    draft: str
    final: str



async def retrieve_node(state: PlayState) -> PlayState:
    # naive: transform query into itself + a few variants, then search
    q = state["query"]
    # Dense search across three collections
    contexts: List[str] = []
    for cname in ("dnd-srd", "fairytaleqa", "writeprompts"):
        try:
            search = qdrant.search(collection_name=cname, query_vector=(await embedder.aencode([q]))[0], limit=6, with_payload=True)
            for hit in search:
                payload = hit.payload or {}
                contexts.append(payload.get("text", ""))
        except Exception:
            pass
    state["context"] = "\n\n---\n\n".join(contexts[:20])
    return state

async def draft_node(state: PlayState) -> PlayState:
    llm = get_llm()
    prompt = DRAFT_PROMPT.format(context=state.get("context", ""), query=state["query"])
    out = await llm.ainvoke(prompt)
    state["draft"] = out if isinstance(out, str) else getattr(out, "content", str(out))
    return state

async def rules_check_node(state: PlayState) -> PlayState:
    llm = get_llm()
    prompt = RULES_CHECK_PROMPT.format(context=state.get("context", ""), draft=state.get("draft", ""))
    out = await llm.ainvoke(prompt)
    state["final"] = out if isinstance(out, str) else getattr(out, "content", str(out))
    return state

# build graph
workflow = StateGraph(PlayState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("draft", draft_node)
workflow.add_node("rules_check", rules_check_node)
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "draft")
workflow.add_edge("draft", "rules_check")
workflow.add_edge("rules_check", END)
app_graph = workflow.compile()
