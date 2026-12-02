"""LangGraph StateGraph orchestrating the 9 ResearchMind AI nodes with bounded routing."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from backend.agents.analyzer import make_analyzer_node
from backend.agents.comparator import make_comparator_node
from backend.agents.experiment_designer import make_experiment_designer_node
from backend.agents.experiment_executor import make_experiment_executor_node
from backend.agents.gap_analyzer import make_gap_analyzer_node
from backend.agents.planner import make_planner_node
from backend.agents.processor import make_processor_node
from backend.agents.reporter import make_reporter_node
from backend.agents.search import make_search_node
from backend.agents.state import AgentDeps, ResearchGraphState


def route_after_search(state: ResearchGraphState) -> str:
    papers = state.get("papers", [])
    attempts = state.get("search_attempts", 0)
    if len(papers) == 0 and attempts < 2:
        return "paper_search"
    if len(papers) == 0:
        return "abort_no_papers"
    return "paper_processing"


def route_after_gap_analysis(state: ResearchGraphState) -> str:
    if state.get("run_experiment", True):
        return "experiment_design"
    return "report_generation"


def build_research_workflow(deps: AgentDeps):
    def abort_no_papers_node(state: ResearchGraphState) -> dict:
        msg = "No verifiable papers were returned by OpenAlex, arXiv, or Semantic Scholar for this query."
        deps.repository.update_run_stage(
            state["run_id"],
            status="failed",
            current_stage="failed",
            progress_pct=100,
            error_message=msg,
            completed=True,
        )
        deps.emit_event(state["run_id"], {"stage": "failed", "progress": 100, "error": msg})
        return {"status": "failed", "error_message": msg}

    graph = StateGraph(ResearchGraphState)
    graph.add_node("research_planner", make_planner_node(deps))
    graph.add_node("paper_search", make_search_node(deps))
    graph.add_node("abort_no_papers", abort_no_papers_node)
    graph.add_node("paper_processing", make_processor_node(deps))
    graph.add_node("paper_analysis", make_analyzer_node(deps))
    graph.add_node("paper_comparison", make_comparator_node(deps))
    graph.add_node("gap_analysis", make_gap_analyzer_node(deps))
    graph.add_node("experiment_design", make_experiment_designer_node(deps))
    graph.add_node("experiment_execution", make_experiment_executor_node(deps))
    graph.add_node("report_generation", make_reporter_node(deps))

    graph.add_edge(START, "research_planner")
    graph.add_edge("research_planner", "paper_search")
    graph.add_conditional_edges(
        "paper_search",
        route_after_search,
        {
            "paper_search": "paper_search",
            "abort_no_papers": "abort_no_papers",
            "paper_processing": "paper_processing",
        },
    )
    graph.add_edge("abort_no_papers", END)
    graph.add_edge("paper_processing", "paper_analysis")
    graph.add_edge("paper_analysis", "paper_comparison")
    graph.add_edge("paper_comparison", "gap_analysis")
    graph.add_conditional_edges(
        "gap_analysis",
        route_after_gap_analysis,
        {
            "experiment_design": "experiment_design",
            "report_generation": "report_generation",
        },
    )
    graph.add_edge("experiment_design", "experiment_execution")
    graph.add_edge("experiment_execution", "report_generation")
    graph.add_edge("report_generation", END)

    return graph.compile()
