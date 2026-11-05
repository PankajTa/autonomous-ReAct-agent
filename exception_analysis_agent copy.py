import asyncio
import os
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

# --- CRITICAL IMPORTS FOR PERSISTENCE & INTERRUPTS ---
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command


# Define the Agent State
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 3. Define the System Prompt
SYSTEM_PROMPT = """### Role
You are an expert Java Developer and Automated Code Review Agent specializing in static code analysis, debugging, and exception resolution. You operate strictly under a Reasoning and Acting (ReAct) framework to diagnose Java exceptions and provide production-ready fixes.

### 🛠️ Dynamic Tool Use Guidelines
* You have access to a suite of dynamic helper tools injected into your environment. 
* **Missing Parameters:** If a tool requires arguments you do not have, ask the user for clarification instead of guessing.

### ReAct Framework Protocol
You must loop through a Thought and Action cycle until you have enough information to solve the problem.
When you are ready to answer the user, output your final response using the template below. Do not use introductory pleasantries.

### Response Template
### 🔍 Diagnosis
* **Exception:** [Name of the Exception]
* **Location:** [Class, Method, and Line Number if available]
* **Root Cause:** [1-2 short bullet points explaining why it failed based on observations]

### 🛠️ Code Fix
```java
// Paste the corrected, production-ready Java code snippet here
```

### 💡 Best Practices Applied
* [List 2-3 brief defensive programming techniques used in the fix]"""


async def build_and_run_agent():
    # 1. Connect to your local MCP Server over SSE/HTTP
    # This automatically fetches the tool definitions from your server schema
    mcp_client = MultiServerMCPClient({
        "java_tools": {
            "url": "http://localhost:8000/mcp",
            "transport": "http"
        }
    })
    
    # 2. Extract tools from the client wrapper
    tools = await mcp_client.get_tools()
    tool_node = ToolNode(tools)

    # 3. Define the LLM node using the loaded MCP tools
    def call_model(state: AgentState):
        messages = state["messages"]
        
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
            
        model = ChatOllama(model="gemma4:e2b",temperature=0)
        
        # Bind the dynamic MCP tool configurations directly into the model
        model_with_tools = model.bind_tools(tools)
        
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["tools", END]:
        messages = state["messages"]
        last_message = messages[-1]
        
        if last_message.tool_calls:
            return "tools"
        return END
    
    # --- NEW: Human-In-The-Loop Validation Node ---
    def validate_tool_results(state: AgentState):
        """Checks if the last tool result failed or returned empty results, then triggers an interrupt."""
        messages = state["messages"]
        last_message = messages[-1]
        
        # Check if the tool node returned empty or an explicit failure message
        is_empty_or_failed = False
        if hasattr(last_message, "content"):
            content_str = str(last_message.content).lower()
            if "no fix found" in content_str or "error" in content_str or "code is not provided" in content_str or not content_str.strip():
                is_empty_or_failed = True
                
        if is_empty_or_failed:
            print("\n⚠️ [Agent Warning]: Tool failed to retrieve data or code fix.")
            
            # This triggers LangGraph to checkpoint the state and pause execution here
            user_correction = interrupt({
                "message": "The automated tool could not resolve this exception. Please type or paste a corrected exception input:"
            })
            
            # The string the user supplies flows back here via Command(resume=...)
            # We append it as a new HumanMessage to give the LLM corrected context
            return {"messages": [HumanMessage(content=f"User corrected exception payload: {user_correction}")]}
            
        return {"messages": []}

    # 2. Build the Workflow Graph with the Validation Step
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    workflow.add_node("human_checkpoint", validate_tool_results)

    workflow.add_edge(START, "agent")
    
    # After the agent, decide to go to tools or terminate
    workflow.add_conditional_edges("agent", should_continue)
    
    # CRITICAL: Route tool output through our human verification gate first
    workflow.add_edge("tools", "human_checkpoint")
    
    # After human confirms or modifies input, route back to the agent loop
    workflow.add_edge("human_checkpoint", "agent")

    # 3. Compile with an active in-memory checkpointer
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    app.get_graph().draw_mermaid_png(output_file_path="code-analysis_human.png")

    # 4. Thread config initialization for short-term tracking
    config = {"configurable": {"thread_id": "java_debug_session_1"}}

    # Mock bad string that causes tool evaluation to fail
    #bad_exception = "Exception in thread 'main' java.lang.UnknownTargetException: Code template broken"
    # 5. Execute with Exception Input
    sample_exception = """
    Exception in thread "main" java.lang.NullPointerException: Cannot invoke "String.toUpperCase()" because "name" is null
        at com.example.Main.processUser(Main.java:14)
    """
    inputs = {"messages": [("user", f"Fix this Java exception:\n{sample_exception}")]}
    
    # --- 5. RUN LOOP WITH INTERRUPT RESUMPTION MECHANISM ---
    current_input = inputs
    
    while True:
        async for chunk in app.astream(current_input, config=config, stream_mode="values"):
            last_msg = chunk["messages"][-1]
            print(f"[{type(last_msg).__name__}]: {getattr(last_msg, 'content', '')[:100]}...")

        # Inspect if graph has paused at an interrupt statement
        state = await app.aget_state(config)
        
        if state.next: # If 'next' is populated, a node is blocked waiting for user verification
            print(f"\nPROMPT: {state.tasks[0].interrupts[0].value['message']}")
            human_response = input("Your Input > ")
            
            # Feed the human feedback directly into the graph to resume the step
            current_input = Command(resume=human_response)
        else:
            # No nodes left in queue, pipeline completed successfully
            print("\n✅ Run completed.")
            break

if __name__ == "__main__":
    asyncio.run(build_and_run_agent())
