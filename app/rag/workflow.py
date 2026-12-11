import logging
import re
from pathlib import Path
from typing import Literal
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.state import AgentState, RouteDecision, EvidenceGrade
from app.rag.vectorstore import get_retriever
from app.services.cache import get_cache_service

logger = logging.getLogger(__name__)
settings = get_settings()


_llm_cache: dict[tuple[str, float], ChatOpenAI] = {}
_web_search_cache: dict[int, TavilySearch] = {}


def llm(model: str | None = None, temperature: float = 0.0):
    chosen_model = model or settings.openai_model
    temp = float(temperature)
    key = (chosen_model, temp)
    if key not in _llm_cache:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing")
        _llm_cache[key] = ChatOpenAI(
            model=chosen_model,
            temperature=temp,
            api_key=settings.openai_api_key,
        )
    return _llm_cache[key]


def _cfg(config: RunnableConfig | None) -> dict:
    if not config:
        return {}
    return config.get("configurable", {}) or {}


def web_search_tool(max_results: int = 5):
    if max_results not in _web_search_cache:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        _web_search_cache[max_results] = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=max_results,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search_cache[max_results]


def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]



_DIRECT_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks?|thank\s+you|bye|how\s+are\s+you|what\s+can\s+you\s+help(\s+me)?\s+with)\b",
    re.IGNORECASE,
)
_KB_KEYWORD_RE = re.compile(
    r"\b(leave|sick|remote|wfh|work\s+from\s+home|payroll|salary|payslip|hr|portal|onboarding|offboarding|"
    r"benefits?|conduct|novacore|peopleprime|holiday|maternity|paternity|allowance|budget|policy|policies|"
    r"attendance|expense|reimbursement|equity|bonus|overtime|p1|p2|p3|p4|medical|insurance)\b",
    re.IGNORECASE,
)


def route_question(state: AgentState, config: RunnableConfig | None = None):
    q = state["question"].strip()
    if _KB_KEYWORD_RE.search(q):
        return {"source_used": "kb", "trace": add_trace(state, "Router → KB (fast)")}
    if _DIRECT_RE.search(q) and len(q.split()) <= 12:
        return {"source_used": "direct", "trace": add_trace(state, "Router → DIRECT (fast)")}

    cfg = _cfg(config)
    router = llm(model=cfg.get("model"), temperature=0.0).with_structured_output(RouteDecision, method="json_mode")
    decision = router.invoke(f"""
You route messages for an enterprise HR policy and employee support assistant.
Use kb for questions about company HR policies, leave, holidays, benefits, payroll,
remote work, attendance, onboarding, performance, expenses, travel, conduct, or employee support.
Use direct only for greetings, thanks, or casual chat that needs no company knowledge.
Question: {state['question']}
Return valid JSON like {{"route":"kb"}}.
""")
    return {"source_used": decision.route, "trace": add_trace(state, f"Router → {decision.route.upper()}")}



def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"



def retrieve_kb(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    docs = get_retriever(top_k=cfg.get("top_k")).invoke(state["current_query"])
    return {"kb_docs": docs, "trace": add_trace(state, f"Private KB retrieval → {len(docs)} chunks")}


def grade_kb(state: AgentState, config: RunnableConfig | None = None):
    if not state.get("kb_docs"):
        return {"kb_grade": "weak", "trace": add_trace(state, "KB evidence grade → WEAK (empty)")}
    cfg = _cfg(config)
    grader = llm(model=cfg.get("model"), temperature=0.0).with_structured_output(EvidenceGrade, method="json_mode")
    context = "\n\n".join(
        f"Source: {Path(d.metadata.get('source', 'unknown')).name}\n{d.page_content}"
        for d in state["kb_docs"]
    )
    grade = grader.invoke(f"""
You grade evidence for an enterprise HR policy and employee support assistant.
Question: {state['question']}
Private company HR KB evidence:\n{context}
Return good if the private KB evidence addresses the policy or operational topic asked—even if multiple internal documents or company entities (e.g., PeoplePrime Technologies and NovaCore Technologies) appear with separate policies.
Return weak only if the private KB clearly lacks the information needed to answer the question.
JSON: {{"grade":"good"}} or {{"grade":"weak"}}.
""")
    return {"kb_grade": grade.grade, "trace": add_trace(state, f"KB evidence grade → {grade.grade.upper()}")}



def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"



def search_web(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    result = web_search_tool(max_results=cfg.get("web_max_results", 5)).invoke({"query": state["current_query"]})
    lines, citations = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("Search answer: " + result["answer"])
        for item in result.get("results", []):
            title, url, content = item.get("title", ""), item.get("url", ""), item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})
    else:
        lines.append(str(result))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(state, "Web fallback → Tavily search"),
    }



def grade_web(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    grader = llm(model=cfg.get("model"), temperature=0.0).with_structured_output(EvidenceGrade, method="json_mode")
    grade = grader.invoke(f"""
Question: {state['question']}
Web evidence:\n{state['web_results']}
Return good if the evidence is sufficient and directly relevant; otherwise weak.
Return valid JSON like {{"grade":"good"}}.
""")
    return {"web_grade": grade.grade, "trace": add_trace(state, f"Web evidence grade → {grade.grade.upper()}")}



def after_web(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"
    limit = state.get("max_retries", settings.max_retries)
    if state["retry_count"] < limit:
        return "rewrite_query"
    return "insufficient"




def rewrite_query(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    rewritten = llm(model=cfg.get("model"), temperature=cfg.get("temperature", 0.0)).invoke(f"""
Rewrite this HR/employee-support question for better private knowledge retrieval and public web search.
Preserve intent, add useful HR/policy keywords, do not answer, return only the query.
Question: {state['question']}
""").content.strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}"),
    }



def generate_from_kb(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    context = "\n\n".join(
        f"[Source: {Path(d.metadata.get('source', 'unknown')).name}]\n{d.page_content}"
        for d in state["kb_docs"]
    )
    answer = llm(model=cfg.get("model"), temperature=cfg.get("temperature", 0.0)).invoke(f"""
You are an enterprise HR policy and employee support copilot. Answer ONLY from the private company HR KB below.
Be concise, practical, respectful, and policy-grounded. If steps are present, present them clearly.
If retrieved documents describe policies for multiple internal entities or handbooks (e.g., PeoplePrime Technologies vs. NovaCore Technologies), state each policy clearly by company/document name.
Do not invent policy details. Mention that the answer is based on the company's private knowledge base.
Question: {state['question']}\n\nPrivate KB:\n{context}
""").content
    citations = []
    seen = set()
    for d in state["kb_docs"]:
        src = d.metadata.get("source", "Private KB")
        if src not in seen:
            seen.add(src)
            citations.append({"title": Path(src).name, "url": "", "type": "private_kb"})
    return {"answer": answer, "source_used": "private_kb", "citations": citations, "trace": add_trace(state, "Answer generation → PRIVATE KB")}



def generate_from_web(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    answer = llm(model=cfg.get("model"), temperature=cfg.get("temperature", 0.0)).invoke(f"""
You are an enterprise HR policy and employee support copilot. The private company HR KB was insufficient.
Answer ONLY from the web evidence below. Clearly say this is external public information and may require HR validation before being treated as company policy or employment guidance.
Question: {state['question']}\n\nWeb evidence:\n{state['web_results']}
""").content
    return {"answer": answer, "source_used": "web_search", "trace": add_trace(state, "Answer generation → WEB SEARCH")}



def direct_answer(state: AgentState, config: RunnableConfig | None = None):
    cfg = _cfg(config)
    answer = llm(model=cfg.get("model"), temperature=cfg.get("temperature", 0.0)).invoke(f"Respond briefly and naturally to: {state['question']}").content
    return {"answer": answer, "source_used": "direct", "trace": add_trace(state, "Direct response → no retrieval")}





def insufficient(state: AgentState):
    return {
        "answer": "I couldn't find enough reliable evidence in the company HR knowledge base or external search to answer confidently. Please contact the HR team or provide more details.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }



def build_graph():
    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "route_question")
    graph.add_conditional_edges("route_question", route_after_router, {
        "retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"
    })
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges("grade_kb", after_kb, {
        "generate_from_kb": "generate_from_kb", "search_web": "search_web"
    })
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges("grade_web", after_web, {
        "generate_from_web": "generate_from_web", "rewrite_query": "rewrite_query", "insufficient": "insufficient"
    })
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)
    return graph.compile()


agent_graph = build_graph()



def ask(
    question: str,
    *,
    top_k: int | None = None,
    max_retries: int | None = None,
    temperature: float = 0.0,
    model: str | None = None,
    web_max_results: int = 5,
    use_cache: bool = True,
):
    chosen_k = settings.top_k if top_k is None else top_k
    chosen_retries = settings.max_retries if max_retries is None else max_retries
    chosen_model = model or settings.openai_model

    cache = get_cache_service() if use_cache else None
    if cache is not None:
        cached_result = cache.get_cached_chat(
            question,
            model=chosen_model,
            top_k=chosen_k,
            max_retries=chosen_retries,
            temperature=temperature,
            web_max_results=web_max_results,
        )
        if cached_result is not None:
            backend = cache.get_status()["backend"]
            cached_result["trace"] = [f"Cache HIT → {backend}", *cached_result.get("trace", [])]
            cached_result["cached"] = True
            cached_result["cache_backend"] = backend
            return cached_result

    initial: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "max_retries": chosen_retries,
        "trace": [],
        "citations": [],
    }
    config = {
        "configurable": {
            "top_k": chosen_k,
            "temperature": temperature,
            "model": chosen_model,
            "web_max_results": web_max_results,
        }
    }
    result = agent_graph.invoke(initial, config=config)
    result["cached"] = False
    if cache is not None:
        stored = cache.set_cached_chat(
            question,
            result,
            model=chosen_model,
            top_k=chosen_k,
            max_retries=chosen_retries,
            temperature=temperature,
            web_max_results=web_max_results,
        )
        backend = cache.get_status()["backend"]
        result["cache_backend"] = backend
        if stored:
            result["trace"] = [*result.get("trace", []), f"Cache MISS → stored in {backend}"]
    return result
