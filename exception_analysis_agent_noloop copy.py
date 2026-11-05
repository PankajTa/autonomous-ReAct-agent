import asyncio
import os
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama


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
    

    # 4. Construct the Workflow Graph
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")

    app = workflow.compile()
    app.get_graph().draw_mermaid_png(output_file_path="code-analysis.png")

    # 5. Execute with Exception Input
    #sample_exception = """
    #Exception in thread "main" java.lang.NullPointerException: Cannot invoke "String.toUpperCase()" because "name" is null
    #    at com.example.Main.processUser(Main.java:14)
    #"""
    sample_exception = """
    java.lang.NullPointerException: null
	at com.here.changemanagement.cache.impl.GroupedTempFeaturesPolygon.unionIntersectingPolygons(GroupedTempFeaturesPolygon.java) ~[classes/:?]
	at com.here.changemanagement.cache.impl.GroupedTempFeaturesPolygon.computeAndGroupBBoxForTempFeatures(GroupedTempFeaturesPolygon.java) ~[classes/:?]
	at com.here.changemanagement.cache.impl.GroupedTempFeaturesPolygon.getFromCache(GroupedTempFeaturesPolygon.java) ~[classes/:?]
	at com.here.changemanagement.cache.impl.FeatureCacheService.initialiseCache(FeatureCacheService.java) ~[classes/:?]
	at com.here.changemanagement.processor.MomFeatureChangeProcessor.processesFeaturesByMetadata(MomFeatureChangeProcessor.java) ~[classes/:?]
    """
    
    inputs = {"messages": [("user", f"Fix this Java exception:\n{sample_exception}")]}
    
    for chunk in app.stream(inputs, stream_mode="values"):
        last_msg = chunk["messages"][-1]
        print(f"\n--- {type(last_msg).__name__} ---")
        print(last_msg.content)

if __name__ == "__main__":
    asyncio.run(build_and_run_agent())
