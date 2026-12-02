from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode

# ---------- 工具 ----------
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气情况。"""
    return {"北京": "晴，25°C", "上海": "多云，22°C"}.get(city, f"无 {city} 数据")

@tool
def calculator(expression: str) -> str:
    """计算数学表达式，如 '3 * (4 + 5)'。"""
    return str(eval(expression))

tools = [get_weather, calculator]
tool_node = ToolNode(tools)

model = ChatOllama(model="qwen3.5:9b", temperature=0,base_url="http://localhost:11434")
model_with_tools = model.bind_tools(tools)

# ---------- 节点与路由 ----------
def call_model(state: MessagesState):
    return {"messages": [model_with_tools.invoke(state["messages"])]}

def should_continue(state: MessagesState):
    return "tools" if state["messages"][-1].tool_calls else END

# ---------- 组装图 ----------
workflow = StateGraph(MessagesState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
workflow.add_edge("tools", "agent")          # 循环边
app = workflow.compile()

# ---------- 运行 ----------
if __name__ == "__main__":
    result = app.invoke(
        {"messages": [HumanMessage(content="北京多少度？上海呢？算一下温差。")]},
        config={"recursion_limit": 20},
    )
    print("最终回答：", result["messages"][-1].content)

    print("\n轨迹：")
    for i, msg in enumerate(result["messages"]):
        tc = getattr(msg, "tool_calls", None)
        print(f"[{i}] {msg.type}: {[t['name'] for t in tc] if tc else str(msg.content)[:60]}")