# Agentic Web Builder

A simple agent‑based coding system built using **LangGraph**, **LangChain**, and **Groq LLMs**.

The system takes a user prompt and automatically plans, breaks down, and writes a frontend project (HTML/CSS/JS or React) using multiple agents.

---

## Agents

1. **Planner Agent** → takes the user prompt and creates engineering plan which will be useful for architect agent
2. **Architect Agent** → converts the plan into step‑by‑step coding tasks with file paths and implimentation steps 
3. **Coder Agent** → implements each step by writing code into files on doning so, it will update coder state in each agentic step and check if the work is done if done the agent will update coder state to **Done** 
4. **Reviewer Agent** → implements each step by reviewing code into files with resoect to every other file on doning so, it will update reviewer state in each agentic step and check if the work is done if done the agent will update reviewer state to **Done** 
5. **LangGraph** → controls the flow and loops the coder until work is complete

The process stops only when the coder marks the project as done.

---

## Agents

### Planner Agent

* Input: user prompt
* Output: `plan`
* Creates a clear engineering plan using prompt engineering

### Architect Agent

* Input: `plan`
* Output: `task_plan`
* Breaks the plan into ordered steps with file paths and descriptions

### Coder Agent

* Input: `task_plan`
* Output: `code`, `coder_state`, `status`
* Writes code step‑by‑step
* Uses tools to read files, write files, and run shell commands
* Loops until `status = done`

---

## LangGraph Flow

```text
User → Planner → Architect → Coder → Reviewer     →  End
                                ↑         ↑  
                   (loop until done) (loop until done)
```

A conditional edge sends control back to the coder if the work is not finished.

---

## Folder Structure

```text
agents/
├── prompt.py   # Prompts for all agents
├── state.py    # state definitiions for aggent to get structured output from llm
├── tool.py     # Tool for performing file input/output 
├── graph.py    # LangGraph workflow


projects/   # Generated projects
```

---

## How to Run

```bash
pip install -r requirement.txt
python agents/graph.py
# remember for project u need to give prompt in graph.py with agent.invoke() method
```

---

