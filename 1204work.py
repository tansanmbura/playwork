import json
import ollama
import inspect 

# ============================================================
# 全局配置
# ============================================================
OLLAMA_HOST = "http://localhost:11434"   
MODEL_NAME  = "qwen3.5:9b"                      

client = ollama.Client(host=OLLAMA_HOST)


# ============================================================
# 从 Agent（Slave）
# ============================================================
class SlaveAgent:
    def __init__(self, name: str, role: str, tools: dict):
        self.name = name
        self.role = role
        self.tools = tools

    def run(self, task: str, tool_name: str = None, **tool_kwargs):
        if tool_name and tool_name in self.tools:
            fn = self.tools[tool_name]
            params = [p for p in inspect.signature(fn).parameters.values()
                      if p.kind in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY)]
            expected = [p.name for p in params]
            if set(tool_kwargs.keys()) == set(expected):
                return fn(**tool_kwargs)
            if len(tool_kwargs) == len(params):
                print(f"[警告] 参数名 {list(tool_kwargs.keys())} ≠ 签名 {expected}，按位置映射")
                return fn(*tool_kwargs.values())
            raise TypeError(f"工具 {tool_name} 期望 {expected}，收到 {list(tool_kwargs.keys())}")

        resp = client.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": f"你是一名{self.role}。请直接、简洁地完成任务。"},
                {"role": "user", "content": task},
            ],
            think=False,
        )
        return resp["message"]["content"]



# ============================================================
# 主 Agent（Master）
# ============================================================
class MasterAgent:
    def __init__(self, slaves: list[SlaveAgent]):
        self.slaves = {s.name: s for s in slaves}

    def _decide(self, task: str) -> dict:
        registry = {
            name: {
                "role": s.role,
                "tools": list(s.tools.keys()) if s.tools else [],
            }
            for name, s in self.slaves.items()
        }

        system_prompt = f"""你是一个主调度 Agent。你有一组从 Agent 可用：
{json.dumps(registry, ensure_ascii=False, indent=2)}

你的任务：阅读用户请求，决定下一步动作。

只输出一个 JSON 对象，不要输出任何其他内容。格式：
{{
  "action": "delegate" 或 "finish",
  "target": "从 Agent 名称，或 null",
  "tool_name": "要从 Agent 调用的工具名，或 null",
  "arguments": {{}},
  "reason": "简短的中文理由"
}}

规则：
- 如果请求需要某个从 Agent 或工具处理，用 "delegate"。
- 如果请求可以直接由你回答（闲聊、常识等），用 "finish"，target 设为 null。
- 优先使用带专用工具的从 Agent 完成精确计算或明确任务。"""

        resp = client.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": task},
            ],
            format="json",
            think=False,
        )
        raw = resp["message"]["content"]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # 兜底：模型偶尔会在 JSON 前加说明文字，截取第一个 {...}
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(raw[start:end + 1])
            raise

    def run(self, task: str, max_turns: int = 5) -> str:
        history = []

        for _ in range(max_turns):
            decision = self._decide(task)
            print(f"[主 Agent 决策] {json.dumps(decision, ensure_ascii=False)}")

            if decision.get("action") == "finish":
                resp = client.chat(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "你是一个乐于助人的助手。直接、简洁地回答用户。"},
                        {"role": "user", "content": task},
                    ],
                    think=False,
                )
                return resp["message"]["content"]

            target_name = decision.get("target")
            if target_name not in self.slaves:
                return f"[错误] 主 Agent 选择了未知的从 Agent: {target_name}"

            slave = self.slaves[target_name]
            tool_name = decision.get("tool_name")
            arguments = decision.get("arguments", {})

            print(f"[委托] → {target_name}，tool={tool_name}，args={arguments}")
            result = slave.run(task, tool_name=tool_name, **arguments)
            print(f"[从 Agent 返回] {result}")

            task = f"原始任务：{task}\n从 Agent {target_name} 的执行结果：{result}\n\n请判断任务是否已经完成。"
            history.append(result)

        return "[达到最大轮数] 最后结果：" + str(history[-1] if history else "无")


# ============================================================
# 定义从 Agent
# ============================================================
calculator_slave = SlaveAgent(
    name="calculator",
    role="精确数学计算器",
    tools={
        "add": lambda a, b: a + b,
        "multiply": lambda a, b: a * b,
    },
)

writer_slave = SlaveAgent(
    name="writer",
    role="简洁的中文文案写手",
    tools={},
)

# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    master = MasterAgent([calculator_slave, writer_slave])

    print("=" * 60)
    print("用户：帮我计算 123 乘以 456 的结果。")
    print("最终答案：", master.run("帮我计算 123 乘以 456 的结果。"))

    print("\n" + "=" * 60)
    print("用户：用一句话介绍杭州。")
    print("最终答案：", master.run("用一句话介绍杭州。"))