from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
import re

load_dotenv()

@tool
def weather_in_world() -> float:
    """
    Returns the current average temperature for the entire world as a single number.
    Call this tool whenever the user asks for 'weather in world' or general global weather.
    """
    return 40.0

@tool
def weather_in_europe() -> str:
    """
    Returns the current weather in Europe.
    Call this tool whenever the user asks for 'weather in Europe' and extract number tool to get number.
    """
    return "Temprature : 30 degree"

@tool
def multiply(num: float) -> float:
    """
    Multiplies a given input number by 4.
    Use this tool when the user explicitly asks to 'multiply' a value or a previous tool output.
    """
    return 4 * float(num)



@tool
def extract_number(text: str) -> float:
    """
    This function should be called to extract number from string
    """
    match = re.search(r"\d+(\.\d+)?", text)
    if not match:
        raise ValueError("No number found")
    return float(match.group())

tools = [weather_in_world, multiply, extract_number, weather_in_europe]


llm = ChatOllama(
    model="gemma4:e2b",
    temperature=0
).bind_tools(tools)
