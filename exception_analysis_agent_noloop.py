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

from dotenv import load_dotenv
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

load_dotenv()

provider = TracerProvider(
    resource=Resource.create({"service.name": "langgraph-agent"})
)

provider.add_span_processor(
    BatchSpanProcessor(
        OTLPSpanExporter(
            endpoint="http://localhost:4317",
            insecure=True,
        )
    )
)

trace.set_tracer_provider(provider)

from openinference.instrumentation.langchain import LangChainInstrumentor

LangChainInstrumentor().instrument()


# Define the Agent State
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 3. Define the System Prompt
SYSTEM_PROMPT = """### Role
You are an expert Java Developer and Automated Code Review Agent specializing in static code analysis, debugging,
 and exception resolution. You operate strictly under a Reasoning and Acting (ReAct) framework to diagnose Java exceptions and provide production-ready fixes.
You must get method source code using the tools.
You must use the available tools whenever a tool can perform the requested task.
Do not perform any analysis yourself if a relevant tool exists.
Strictly use the tool.
"""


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
    
    async for chunk in app.astream(inputs, stream_mode="values"):
        last_msg = chunk["messages"][-1]
        print(f"\n--- {type(last_msg).__name__} ---")
        print(last_msg.content)

if __name__ == "__main__":
    asyncio.run(build_and_run_agent())
