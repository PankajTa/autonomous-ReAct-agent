from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm, tools


SYSTEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
You must use the available tools whenever a tool can perform the requested task.
Do not perform calculations yourself if a relevant tool exists.
Do not ask the user for clarification if a tool description matches the keywords in the query.
"""


def run_agent_reasoning_engine(state: MessagesState) -> MessagesState:
    response = llm.invoke(
        [{"role": "system", "content": SYSTEM_MESSAGE}, *state["messages"]]
    )

    return {"messages": [response]}


tool_node = ToolNode(tools)