from langchain_groq import ChatGroq
from langchain.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import os
from pydantic import BaseModel,Field
from state import *
from prompt import *
from langchain.agents import create_agent
from tool import *
from langgraph.graph import StateGraph, END,MessagesState
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ['LANGSMITH_API_KEY'] = os.getenv('LANGSMITH_API_KEY')
os.environ['LANGSMITH_WORKSPACE_ID'] = os.getenv('WORKSPACE')
os.environ['LANGSMITH_TRACING'] = "true"

groq_llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0.5
)

class AgentState(MessagesState):
    next_agent: str

def planner_agent(state:dict):
    prompt = planner_prompt(state["user_prompt"])
    response = groq_llm.with_structured_output(Plan).invoke(prompt)
    return {"plan": response}


def architect_agent(state:dict):
    plan : Plan = state["plan"]
    prompt = architect_prompt(state["plan"])
    response = groq_llm.with_structured_output(TaskPlan).invoke(prompt)
    response.plan = plan
    return {"task_plan": response}

def coder_agent(state: dict) -> dict:
    """LangGraph agent that uses tools read_file, write_file, list_files, get_current_directory for code generation that takes in a TaskPlan and returns a CoderState. the CoderState contains the current step index and status.if all the coding step is completed, the status is DONE."""

    coder_state: CoderState = state.get("coder_state")
    if coder_state is None:
        coder_state = CoderState(task_plan=state["task_plan"], current_step_idx=0)

    steps = coder_state.task_plan.implementation_steps
    if coder_state.current_step_idx >= len(steps):
        return {"coder_state": coder_state, "status": "DONE"}

    current_task = steps[coder_state.current_step_idx]
    existing_content = read_file.run(current_task.filepath)

    system_prompt = coder_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"Existing content:\n{existing_content}\n"
        "Use write_file(path, content) to save your changes."
    )

    coder_tools = [read_file, write_file, list_files, get_current_directory]
    react_agent = create_agent(groq_llm, coder_tools)

    react_agent.invoke({"messages": [{"role": "system", "content": system_prompt},
                                     {"role": "user", "content": user_prompt}]})

    coder_state.current_step_idx += 1
    return {"coder_state": coder_state}

def review_agent(state:dict) -> dict:
    """Agent which is provided with tools write file and read_files main task of this agent is to look into the code in the files and fix the code if needed it can be linking html css and js or any other task."""

    coder_state : CoderState = state['coder_state']
    steps = coder_state.task_plan.implementation_steps
    review_state : ReviewState = state['review_state']
    if review_state is None:
        review_state = ReviewState(current_step_idx=0, review="", coder_state=coder_state)

    if review_state.current_step_idx >= len(steps):
        return {"review_state": review_state, "status": "DONE"}
    
    current_task = steps[coder_state.current_step_idx]
    existing_content = read_file.run(current_task.filepath)

    system_prompt = reviewer_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"coder_state: {review_state.coder_state}\n"
        f"Existing content:\n{existing_content}\n"
        "Use write_file(path, content) to save your changes.remember that you need to see coder_state's files to fix the code in File if needed."
    )

    coder_tools = [read_file, write_file, list_files, get_current_directory]
    react_agent = create_agent(groq_llm, coder_tools)

    react_agent.invoke({"messages": [{"role": "system", "content": system_prompt},
                                     {"role": "user", "content": user_prompt}]})

    review_state.current_step_idx += 1
    return {"review_state": review_state}




    

graph = StateGraph(dict)

graph.add_node("planner", planner_agent)
graph.add_node("architect", architect_agent)
graph.add_node("coder", coder_agent)
graph.add_node("reviewer", review_agent)

graph.add_edge("planner", "architect")
graph.add_edge("architect", "coder")
graph.add_conditional_edges(
    "coder",
    lambda s:"reviewer" if s.get('status') == 'DONE' else "coder",
    {"reviewer": "reviewer", "coder": "coder"}
    )

graph.add_conditional_edges(
    "reviewer",
    lambda s:"END" if s.get('status') == 'DONE' else "reviewer",
    {"END": END, "reviewer": "reviewer"}
    )

graph.set_entry_point("planner")

agent = graph.compile()

print(agent)

if __name__ == "__main__":
    result = agent.invoke({"user_prompt": "Build a calculator that can add, subtract, multiply, and divide two numbers and keep the feature of having a history."},
                          {"recursion_limit": 100})
    print("Final State:", result)
