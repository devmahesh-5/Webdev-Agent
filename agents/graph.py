from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import os
from typing import Optional, TypedDict
from state import Plan, TaskPlan, CoderState, ReviewState
from prompt import planner_prompt, architect_prompt, coder_system_prompt, reviewer_system_prompt
from langgraph.prebuilt import create_react_agent
from tool import read_file, write_file, list_files, get_current_directory, run_cmd, init_project_root
from langgraph.graph import StateGraph, END, START

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ['LANGSMITH_API_KEY'] = os.getenv('LANGSMITH_API_KEY')
os.environ['LANGSMITH_WORKSPACE_ID'] = os.getenv('WORKSPACE')
os.environ['LANGSMITH_TRACING'] = "true"

groq_llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0.5
)

class AgentState(TypedDict):
    user_prompt: str
    plan: Optional[Plan]
    task_plan: Optional[TaskPlan]
    coder_state: Optional[CoderState]
    review_state: Optional[ReviewState]
    status: Optional[str]

def planner_agent(state: AgentState):
    prompt = planner_prompt(state["user_prompt"])
    response = groq_llm.with_structured_output(Plan).invoke(prompt)
    return {"plan": response}

def architect_agent(state: AgentState):
    plan: Plan = state["plan"]
    prompt = architect_prompt(plan)
    response = groq_llm.with_structured_output(TaskPlan).invoke(prompt)
    # taskPlan model has extra="allow" and we want to keep the plan ref if needed, 
    # but based on prompt it's mostly about implementation_steps
    return {"task_plan": response}

def coder_agent(state: AgentState) -> dict:
    coder_state = state.get("coder_state")
    if coder_state is None:
        coder_state = CoderState(task_plan=state["task_plan"], current_step_idx=0)

    steps = coder_state.task_plan.implementation_steps
    if coder_state.current_step_idx >= len(steps):
        return {"status": "DONE"}

    current_task = steps[coder_state.current_step_idx]
    existing_content = read_file.invoke({"path": current_task.filepath})

    system_prompt = coder_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"Existing content:\n{existing_content}\n"
        "Use write_file(path, content) to save your changes."
    )

    print(f"--- Coding Step {coder_state.current_step_idx + 1}/{len(steps)}: {current_task.filepath} ---")
    coder_tools = [read_file, write_file, list_files, get_current_directory]
    agent_executor = create_react_agent(groq_llm, coder_tools, prompt=system_prompt)
    
    try:
        agent_executor.invoke({"messages": [HumanMessage(content=user_prompt)]})
    except Exception as e:
        print(f"Error in coder_agent for {current_task.filepath}: {e}")

    coder_state.current_step_idx += 1
    return {"coder_state": coder_state, "status": None}

def review_agent(state: AgentState) -> dict:
    coder_state = state.get('coder_state')
    steps = coder_state.task_plan.implementation_steps
    review_state = state.get('review_state')
    if review_state is None:
        review_state = ReviewState(current_step_idx=0, coder_state=coder_state)

    if review_state.current_step_idx >= len(steps):
        return {"status": "DONE"}

    current_task = steps[review_state.current_step_idx]
    existing_content = read_file.invoke({"path": current_task.filepath})

    system_prompt = reviewer_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"Existing content:\n{existing_content}\n\n"
        "Review this file for correctness and integration.\n"
        "If changes are required, rewrite the FULL file using write_file(path, content).\n"
        "If no changes are required, do nothing."
    )

    print(f"--- Reviewing Step {review_state.current_step_idx + 1}/{len(steps)}: {current_task.filepath} ---")
    
    review_tools = [read_file, write_file, list_files, get_current_directory, run_cmd]
    agent_executor = create_react_agent(groq_llm, review_tools, prompt=system_prompt)

    agent_executor.invoke({"messages": [HumanMessage(content=user_prompt)]})

    review_state.current_step_idx += 1
    return {"review_state": review_state, "status": None}

def coder_should_continue(state: AgentState):
    if state.get("status") == "DONE":
        return "reviewer"
    return "coder"

def reviewer_should_continue(state: AgentState):
    if state.get("status") == "DONE":
        return END
    return "reviewer"

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_agent)
workflow.add_node("architect", architect_agent)
workflow.add_node("coder", coder_agent)
workflow.add_node("reviewer", review_agent)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "architect")
workflow.add_edge("architect", "coder")

workflow.add_conditional_edges(
    "coder",
    coder_should_continue,
)

workflow.add_conditional_edges(
    "reviewer",
    reviewer_should_continue,
)

app = workflow.compile()

if __name__ == "__main__":
    init_project_root()
    result = app.invoke({"user_prompt": "Build a simple landing page for a coffee shop with a menu section and contact info."},
                          {"recursion_limit": 100})
    print("Final State Status:", result.get("status"))
