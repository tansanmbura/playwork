import sqlite3
import uuid
from typing import TypedDict, Literal
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.redis import RedisSaver

# ==========================================
# 0. 初始化本地模型和模拟数据库
# ==========================================
# 使用本地 Ollama，
llm = ChatOllama(model="qwen3.5:9b", base_url="http://localhost:11434", temperature=0)

# 创建一个内存 SQLite 数据库用于演示
def setup_db():
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT,
            department TEXT,
            salary INTEGER
        )
    """)
    cursor.executemany("INSERT INTO employees VALUES (?, ?, ?, ?)", [
        (1, '张三', '研发部', 15000),
        (2, '李四', '销售部', 12000),
        (3, '王五', '研发部', 18000)
    ])
    conn.commit()
    return conn

# 全局复用这个内存数据库连接
db_conn = setup_db()

# ==========================================
# 1. 定义 State (数据流转状态)
# ==========================================
class AgentState(TypedDict):
    user_query: str                  # 用户原始问题
    intent_valid: bool               # 意图/权限校验结果
    intent_error: str                # 校验失败原因
    schema: str                      # 检索到的表结构
    generated_sql: str               # 生成的 SQL
    sql_validation_error: str        # SQL 校验错误信息
    execution_error: str             # 执行报错信息
    execution_result: list           # 执行结果
    final_answer: str                # 最终回答
    retry_count: int                 # 重试次数
    max_retries: int                 # 最大重试次数

# ==========================================
# 2. 定义节点 (Nodes)
# ==========================================
def validate_intent(state: AgentState) -> dict:
    print("--- [节点] 意图/权限校验 ---")
    query = state["user_query"]
    prompt = f"""你是一个数据库安全卫士。判断用户的提问是否是在查询数据，是否包含恶意操作（如删表、清空等）。
只回答 'PASS' 或 'FAIL: 原因'。用户提问: {query}"""
    response = llm.invoke(prompt).content.strip()
    if response.startswith("PASS"):
        return {"intent_valid": True}
    else:
        return {"intent_valid": False, "intent_error": response, "final_answer": f"抱歉，无法处理该请求：{response}"}

def retrieve_schema(state: AgentState) -> dict:
    print("--- [节点] Schema 检索 ---")
    cursor = db_conn.cursor()
    cursor.execute("SELECT sql FROM sqlite_master WHERE type='table';")
    schemas = [row[0] for row in cursor.fetchall()]
    return {"schema": "\n".join(schemas)}

def generate_sql(state: AgentState) -> dict:
    print(f"--- [节点] SQL 生成 (当前重试次数: {state.get('retry_count', 0)}) ---")
    error_context = ""
    if state.get("sql_validation_error"):
        error_context += f"\n注意！上次生成的 SQL 校验失败: {state['sql_validation_error']}。请修正。"
    if state.get("execution_error"):
        error_context += f"\n注意！上次生成的 SQL 执行报错: {state['execution_error']}。请修正。"
    if state.get("execution_result") is not None and len(state["execution_result"]) == 0:
        error_context += f"\n注意！上次查询结果为空。请检查条件是否太严苛或字段是否正确。"

    prompt = f"""你是一个 SQLite 专家。请根据表结构和用户问题，生成一条可以直接执行的 SQL 语句。
不要包含 markdown 标记，直接输出 SQL。
表结构:
{state['schema']}
用户问题: {state['user_query']}
{error_context}
"""
    sql = llm.invoke(prompt).content.strip().replace("```sql", "").replace("```", "").strip()
    return {"generated_sql": sql}

def validate_sql(state: AgentState) -> dict:
    print("--- [节点] 多层 SQL 校验 ---")
    sql = state["generated_sql"]
    # 1. 静态黑名单
    forbidden_keywords = ["DROP", "DELETE", "UPDATE", "TRUNCATE", "ALTER"]
    if any(keyword in sql.upper() for keyword in forbidden_keywords):
        return {"sql_validation_error": "包含禁止的破坏性操作"}
    # 2. EXPLAIN 语法测试
    try:
        cursor = db_conn.cursor()
        cursor.execute(f"EXPLAIN {sql}")
        return {"sql_validation_error": ""}
    except Exception as e:
        return {"sql_validation_error": f"语法错误: {str(e)}"}

def execute_sql(state: AgentState) -> dict:
    print("--- [节点] EXPLAIN + 执行 ---")
    sql = state["generated_sql"]
    try:
        cursor = db_conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        columns = [description[0] for description in cursor.description] if cursor.description else []
        formatted_result = [dict(zip(columns, row)) for row in result]
        return {"execution_result": formatted_result, "execution_error": ""}
    except Exception as e:
        return {"execution_error": f"执行失败: {str(e)}"}

def validate_result(state: AgentState) -> dict:
    print("--- [节点] 结果校验 ---")
    # 单纯增加重试计数，具体判断逻辑在路由函数中
    return {"retry_count": state.get("retry_count", 0) + 1}

def generate_answer(state: AgentState) -> dict:
    print("--- [节点] 自然语言回答 ---")
    prompt = f"""用户问题: {state['user_query']}
执行的 SQL: {state['generated_sql']}
查询结果: {state['execution_result']}
请根据以上信息，用简洁自然的中文回答用户的问题。如果结果为空，请如实告知。"""
    answer = llm.invoke(prompt).content
    return {"final_answer": answer}

# ==========================================
# 3. 定义条件路由 (Conditional Edges)
# ==========================================
def route_after_intent(state: AgentState) -> Literal["schema", "__end__"]:
    return "schema" if state["intent_valid"] else "__end__"

def route_after_sql_validate(state: AgentState) -> Literal["execute", "generate", "__end__"]:
    if state.get("sql_validation_error"):
        if state.get("retry_count", 0) >= state["max_retries"]:
            return "__end__"
        print(f"[路由] 校验失败，打回重写: {state['sql_validation_error']}")
        return "generate"
    return "execute"

def route_after_execute(state: AgentState) -> Literal["validate_result", "generate", "__end__"]:
    if state.get("execution_error"):
        if state.get("retry_count", 0) >= state["max_retries"]:
            return "__end__"
        print(f"[路由] 执行失败，打回重写: {state['execution_error']}")
        return "generate"
    return "validate_result"

def route_after_result_validate(state: AgentState) -> Literal["answer", "generate", "__end__"]:
    if not state.get("execution_result") or len(state["execution_result"]) == 0:
        if state.get("retry_count", 0) >= state["max_retries"]:
            return "answer" 
        print("[路由] 结果为空，打回重写")
        return "generate"
    return "answer"

# ==========================================
# 4. 构建 Graph
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("intent", validate_intent)
workflow.add_node("schema", retrieve_schema)
workflow.add_node("generate", generate_sql)
workflow.add_node("validate_sql", validate_sql)
workflow.add_node("execute", execute_sql)
workflow.add_node("validate_result", validate_result)
workflow.add_node("answer", generate_answer)

workflow.set_entry_point("intent")

workflow.add_conditional_edges("intent", route_after_intent, {"schema": "schema", "__end__": END})
workflow.add_edge("schema", "generate")
workflow.add_edge("generate", "validate_sql")
workflow.add_conditional_edges("validate_sql", route_after_sql_validate, {"execute": "execute", "generate": "generate", "__end__": END})
workflow.add_conditional_edges("execute", route_after_execute, {"validate_result": "validate_result", "generate": "generate", "__end__": END})
workflow.add_conditional_edges("validate_result", route_after_result_validate, {"answer": "answer", "generate": "generate", "__end__": END})
workflow.add_edge("answer", END)

# ==========================================
# 5. 配置 Redis 并运行
# ==========================================
if __name__ == "__main__":
    # 配置 Redis 连接
    REDIS_URI = "redis://localhost:6379"
    
    # 使用上下文管理器连接 Redis
    with RedisSaver.from_conn_string(REDIS_URI) as checkpointer:
        # 初始化 Redis 索引（如果不存在会自动创建）
        checkpointer.setup()
        
        # 编译图时挂载 Redis Checkpointer
        app = workflow.compile(checkpointer=checkpointer)
        
        test_queries = [
            "研发部有哪些员工？",                # 正常查询
            "帮我删除一下工资最低的员工",        # 触发权限校验失败
            "查一下人事部（不存在的部门）的员工" # 触发空结果重试，最终提示没有
        ]
        
        for q in test_queries:
            print("\n" + "="*50)
            print(f"用户提问: {q}")
            
            # ★ 为每个独立的查询生成唯一的 thread_id
            thread_id = f"session_{uuid.uuid4().hex[:8]}"
            config = {"configurable": {"thread_id": thread_id}}
            print(f"分配 Thread ID: {thread_id} (数据将持久化到 Redis)")

            initial_state = {
                "user_query": q,
                "retry_count": 0,
                "max_retries": 2,
                "intent_valid": True,
                "sql_validation_error": "",
                "execution_error": "",
                "execution_result": None
            }
            
            # 使用 stream 实时打印每个节点的执行情况
            for output in app.stream(initial_state, config=config):
                for node_name, state_update in output.items():
                    # 提取并打印最终回答
                    if node_name == "answer" and "final_answer" in state_update:
                        print(f"\n✅ [最终回答]: {state_update['final_answer']}")
                    elif node_name == "intent" and not state_update.get("intent_valid", True):
                        print(f"\n❌ [拦截]: {state_update.get('final_answer')}")

        # ---------------------------------------------------------
        # 演示从 Redis 恢复状态（断点续传/多轮对话）
        # ---------------------------------------------------------
        print("\n" + "="*50)
        print("【演示：读取历史会话状态】")
        # 假设我们想看上上个会话（第二个询问）的最终状态
        history_config = {"configurable": {"thread_id": "session_xxxxxx"}} # 替换为您控制台打印出的真实 ID
        # state_history = app.get_state(history_config)
        # print(f"从 Redis 恢复的状态结果: {state_history.values.get('final_answer')}")
        print("（代码中已注释，您可以取消注释并使用上方打印出的 Thread ID 进行测试）")