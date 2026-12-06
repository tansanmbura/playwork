import json
import inspect
import ollama

# ============================================================
# 全局配置
# ============================================================
OLLAMA_HOST = "http://localhost:11434"
MODEL_NAME  = "qwen3.5:9b"
client = ollama.Client(host=OLLAMA_HOST)


def _safe(v, max_len: int = 240) -> str:
    """把任意值转成短字符串，防止状态快照撑爆 prompt"""
    s = str(v)
    return s if len(s) <= max_len else s[:max_len] + "...(截断)"


# ============================================================
# 运行时状态：中间结果可被覆写
# ============================================================
class AgentState:
    def __init__(self, task: str):
        self.original_task = task
        self.current_goal  = task          # 可被 rewrite 重写
        self.results: dict = {}            # 中间结果，key 可覆写
        self.rewrite_log: list = []        # 重写历史，防止死循环
        self.turn = 0
        self.last_action = None
        self.last_result = None

    # ---- 写入新结果（不覆盖）----
    def set_result(self, key: str, value, reason: str = ""):
        self.results[key] = value

    # ---- 覆写已有结果 ----
    def rewrite_result(self, key: str, value, reason: str = ""):
        old = self.results.get(key)
        self.results[key] = value
        self.rewrite_log.append({
            "type": "result", "key": key,
            "old": _safe(old), "new": _safe(value),
            "reason": reason, "turn": self.turn,
        })

    # ---- 重写当前目标 ----
    def rewrite_goal(self, new_goal: str, reason: str = ""):
        old = self.current_goal
        self.current_goal = new_goal
        self.rewrite_log.append({
            "type": "goal",
            "old": old, "new": new_goal,
            "reason": reason, "turn": self.turn,
        })

    # ---- 给 LLM 看的快照 ----
    def snapshot(self) -> dict:
        return {
            "original_task":  self.original_task,
            "current_goal":   self.current_goal,
            "results":        {k: _safe(v) for k, v in self.results.items()},
            "last_action":    self.last_action,
            "last_result":    _safe(self.last_result),
            "recent_rewrites": self.rewrite_log[-3:],   # 只带最近 3 条
            "turn":           self.turn,
        }


# ============================================================
# 从 Agent：工具执行统一返回 {"status": "ok"|"error", ...}
# ============================================================
class SlaveAgent:
    def __init__(self, name: str, role: str, tools: dict):
        self.name  = name
        self.role  = role
        self.tools = tools

    def run(self, task: str, tool_name: str = None, **tool_kwargs):
        if tool_name and tool_name in self.tools:
            try:
                fn = self.tools[tool_name]
                params = [p for p in inspect.signature(fn).parameters.values()
                          if p.kind in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY)]
                expected = [p.name for p in params]

                # ① 名字完全匹配
                if set(tool_kwargs.keys()) == set(expected):
                    return {"status": "ok", "value": fn(**tool_kwargs)}
                # ② 名字不匹配但数量匹配 → 按位置兜底
                if len(tool_kwargs) == len(params):
                    print(f"[警告] 参数名 {list(tool_kwargs.keys())} ≠ {expected}，按位置映射")
                    return {"status": "ok", "value": fn(*tool_kwargs.values())}
                # ③ 数量都不对 → 明确错误（不抛异常）
                return {"status": "error",
                        "message": f"工具 {tool_name} 期望 {expected}，收到 {list(tool_kwargs.keys())}"}
            except Exception as e:
                return {"status": "error", "message": f"{type(e).__name__}: {e}"}

        # 无工具 → LLM 角色扮演
        resp = client.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": f"你是一名{self.role}。请直接、简洁地完成任务。"},
                {"role": "user",   "content": task},
            ],
            think=False,
        )
        return {"status": "ok", "value": resp["message"]["content"]}


# ============================================================
# 主 Agent
# ============================================================
class MasterAgent:
    def __init__(self, slaves: list, max_rewrites: int = 6):
        self.slaves = {s.name: s for s in slaves}
        self.max_rewrites = max_rewrites

    # ---------- 决策 ----------
    def _decide(self, state: AgentState) -> dict:
        registry = {
            name: {
                "role":  s.role,
                "tools": {t: str(inspect.signature(fn)) for t, fn in (s.tools or {}).items()},
            }
            for name, s in self.slaves.items()
        }

        system_prompt = f"""你是一个主调度 Agent，可以随时根据中间结果动态调整策略。

## 可用从 Agent
{json.dumps(registry, ensure_ascii=False, indent=2)}

## 当前状态
{json.dumps(state.snapshot(), ensure_ascii=False, indent=2)}

## 可选动作（只输出一个 JSON）

### 1. delegate - 委托从 Agent 执行
{{"action":"delegate","target":"从Agent名","tool_name":"工具或null","arguments":{{}},"result_key":"存到results的键名","reason":"..."}}

### 2. rewrite - 覆写中间结果或重写目标
当中间结果需要修正、或原目标理解有误时使用。
{{"action":"rewrite","rewrite_target":"result"或"goal","rewrite_key":"target=result时必填","rewrite_value":"新值","reason":"..."}}

### 3. retry - 带修正参数重试上一步
{{"action":"retry","target":"从Agent名","tool_name":"...","arguments":{{}},"result_key":"...","reason":"..."}}

### 4. finish - 结束并输出最终回答
{{"action":"finish","final_answer":"给用户的最终回答","reason":"..."}}

## 决策原则
1. 精确计算走工具，不要凭 LLM 心算
2. 工具返回 status=error 时，分析原因后 rewrite 或 retry
3. 中间结果不符合预期（精度、类型、语义）时，用 rewrite 覆写
4. 发现原目标理解有误时，用 rewrite 重写 current_goal
5. 已经重写过的键不要重复写相同值
6. 只输出 JSON，不要其他文字"""

        resp = client.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": state.current_goal},
            ],
            format="json",
            think=False,
        )
        raw = resp["message"]["content"]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            s, e = raw.find("{"), raw.rfind("}")
            if s != -1 and e > s:
                return json.loads(raw[s:e + 1])
            raise

    # ---------- 动作执行 ----------
    def _do_delegate(self, state: AgentState, decision: dict):
        target = decision.get("target")
        if target not in self.slaves:
            state.last_action = "delegate_error"
            state.last_result = f"未知从 Agent: {target}"
            return
        slave = self.slaves[target]
        try:
            result = slave.run(
                state.current_goal,
                tool_name=decision.get("tool_name"),
                **(decision.get("arguments") or {}),
            )
        except Exception as e:
            result = {"status": "error", "message": f"{type(e).__name__}: {e}"}

        key = decision.get("result_key") or f"step_{state.turn}"
        state.set_result(key, result)
        state.last_action = "delegate"
        state.last_result = result
        print(f"[委托] → {target} | 结果存入 results['{key}'] = {_safe(result)}")

    def _do_rewrite(self, state: AgentState, decision: dict):
        # 死循环保护：同一 key 连续两次重写成相同值 → 跳过
        target = decision.get("rewrite_target")
        key    = decision.get("rewrite_key")
        value  = decision.get("rewrite_value")
        same = [
            r for r in state.rewrite_log
            if r["type"] == target
            and r.get("key") == key
            and r["new"] == _safe(value)
        ]
        if len(same) >= 1:
            state.last_action = "rewrite_skipped"
            state.last_result = "检测到重复 rewrite，跳过"
            print(f"[重写] 跳过（重复写入 {key}={_safe(value)}）")
            return

        if target == "goal":
            state.rewrite_goal(value, decision.get("reason", ""))
            print(f"[重写目标] {_safe(state.current_goal)}")
        elif target == "result":
            state.rewrite_result(key, value, decision.get("reason", ""))
            print(f"[覆写结果] results['{key}'] → {_safe(value)}")
        else:
            state.last_action = "rewrite_error"
            state.last_result = f"未知 rewrite_target: {target}"
            return

        state.last_action = "rewrite"
        state.last_result = state.snapshot()

    def _do_retry(self, state: AgentState, decision: dict):
        # retry 本质是带修正参数的 delegate
        self._do_delegate(state, decision)
        state.last_action = "retry"

    # ---------- 主循环 ----------
    def _llm_final(self, state: AgentState) -> str:
        ctx = json.dumps(state.snapshot(), ensure_ascii=False)
        resp = client.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "根据以下执行状态，给出简洁的最终回答。"},
                {"role": "user",   "content": ctx},
            ],
            think=False,
        )
        return resp["message"]["content"]

    def run(self, task: str, max_turns: int = 8) -> str:
        state = AgentState(task)

        for _ in range(max_turns):
            state.turn += 1
            decision = self._decide(state)
            action = decision.get("action")
            print(f"\n[turn {state.turn}] 决策: {json.dumps(decision, ensure_ascii=False)}")

            if action == "finish":
                return decision.get("final_answer") or self._llm_final(state)

            if action == "delegate":
                self._do_delegate(state, decision)
            elif action == "rewrite":
                self._do_rewrite(state, decision)
            elif action == "retry":
                self._do_retry(state, decision)
            else:
                state.last_action = "unknown"
                state.last_result = f"未知动作: {action}"

            # 重写次数熔断
            if len(state.rewrite_log) >= self.max_rewrites:
                print("[熔断] 重写次数达到上限，强制收尾")
                return self._llm_final(state)

        return self._llm_final(state) + "\n(达到最大轮数)"


# ============================================================
# 工具 & 从 Agent 定义
# ============================================================
def _add(a, b): return a + b
def _multiply(a, b): return a * b
def _divide(a, b):
    if b == 0:
        raise ZeroDivisionError("除数不能为 0")
    return a / b

calculator_slave = SlaveAgent(
    name="calculator",
    role="精确数学计算器",
    tools={"add": _add, "multiply": _multiply, "divide": _divide},
)

writer_slave = SlaveAgent(
    name="writer",
    role="简洁的中文文案写手",
    tools={},
)


# ============================================================
# 演示
# ============================================================
if __name__ == "__main__":
    master = MasterAgent([calculator_slave, writer_slave])

    print("=" * 70)
    print("场景 A：工具错误 → 主 Agent 重写目标")
    print("用户：把 100 除以 0，告诉我结果。")
    print("-" * 70)
    print("最终答案：", master.run("把 100 除以 0，告诉我结果。"))

    print("\n" + "=" * 70)
    print("场景 B：中间结果驱动动态分支")
    print("用户：先算 5+7，如果结果大于 10 就再乘以 2，否则加 1。")
    print("-" * 70)
    print("最终答案：", master.run("先算 5+7，如果结果大于 10 就再乘以 2，否则加 1。"))

    print("\n" + "=" * 70)
    print("场景 C：浮点精度暴露 → 主 Agent 识别并解释")
    print("用户：计算 10 除以 3，再把结果乘以 3，看是否等于 10。")
    print("-" * 70)
    print("最终答案：", master.run("计算 10 除以 3，再把结果乘以 3，看是否等于 10。"))