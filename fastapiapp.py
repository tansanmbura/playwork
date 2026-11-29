#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import json
import os
import re
import threading
from collections import deque

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

# --------------------------------------------------------------------------- #
# 一、配置
# --------------------------------------------------------------------------- #
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OPENAI_BASE = BASE_URL + "/v1"
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:9b").strip()

TEMPERATURE = float(os.getenv("TEMPERATURE", "1.2"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "320"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "8"))

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "你是一个聊天助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语。"
    "每次回答尽量简短，控制在 120 字以内。",
)


model = ChatOpenAI(
    model=MODEL,
    base_url=OPENAI_BASE,
    api_key="123",          
    temperature=TEMPERATURE,
    top_p=TOP_P,
    max_tokens=MAX_TOKENS,
    reasoning_effort="none",
)


SESSIONS: dict[str, deque] = {}
LOCK = threading.Lock()

THINK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)


def strip_think(text: str) -> str:
    """即使关掉了思考，也兜一手：把 <think>…</think> 抹掉。"""
    return THINK_RE.sub("", text or "").strip()


def get_messages(session_id: str) -> list:
    with LOCK:
        history = list(SESSIONS.get(session_id, []))
    return [SystemMessage(content=SYSTEM_PROMPT)] + history


def save_turn(session_id: str, human: HumanMessage, ai: AIMessage) -> None:
    with LOCK:
        box = SESSIONS.setdefault(session_id, deque(maxlen=HISTORY_TURNS * 2))
        box.append(human)
        box.append(ai)


# --------------------------------------------------------------------------- #
# FastAPI 接口
# --------------------------------------------------------------------------- #
app = FastAPI(title="本地 Ollama 聊天 (qwen3.5:9b)", version="2.0")


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, description="用户说的话")
    session_id: str = Field("default", description="会话 id，用来分开不同聊天")


def _question(req: ChatIn) -> str:
    text = req.message.strip()
    if not text:
        raise HTTPException(422, "message 不能为空")
    return text


def _model_error(exc: Exception) -> HTTPException:
    return HTTPException(
        503,
        f"调用本机模型失败（{OPENAI_BASE} / {MODEL}）：{exc}。"
        f"先确认 ollama 在跑：ollama serve（模型目录 D:\\localmodel）",
    )


@app.get("/api/health")
def health():
    try:
        resp = httpx.get(f"{BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        names = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as exc:
        return {"ok": False, "ollama": str(exc), "base_url": OPENAI_BASE,
                "model": MODEL, "models": []}
    return {
        "ok": MODEL in names,
        "ollama": "ok",
        "base_url": OPENAI_BASE,
        "model": MODEL,
        "models": names,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }


@app.post("/api/chat")
def chat(req: ChatIn):
    """一问一答：messages 里加一条 HumanMessage，调模型，再把 AIMessage 收回去。"""
    question = _question(req)
    messages = get_messages(req.session_id)
    human = HumanMessage(content=question)
    messages.append(human)
    try:
        ai = model.invoke(messages)
    except Exception as exc:
        raise _model_error(exc) from exc
    ai = AIMessage(content=strip_think(ai.content))
    save_turn(req.session_id, human, ai)
    return {"reply": ai.content, "model": MODEL, "session_id": req.session_id,
            "turns": len(list(SESSIONS.get(req.session_id, []))) // 2}


@app.post("/api/chat/stream")
def chat_stream(req: ChatIn):
    """流式版本：边生成边推给浏览器（SSE）。"""
    question = _question(req)
    messages = get_messages(req.session_id)
    human = HumanMessage(content=question)
    messages.append(human)

    def event(payload: dict) -> str:
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    def generator():
        yield event({"type": "meta", "model": MODEL})
        parts: list[str] = []
        try:
            for chunk in model.stream(messages):
                piece = chunk.content or ""
                if piece:
                    parts.append(piece)
                    yield event({"type": "delta", "text": piece})
        except Exception as exc:
            yield event({"type": "error", "message": str(exc)})
            return
        answer = strip_think("".join(parts))
        save_turn(req.session_id, human, AIMessage(content=answer))
        yield event({"type": "done", "reply": answer})

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/messages")
def show_messages(session_id: str = "default"):
    """看看现在发给模型的 messages 长什么样（就是 test2.py 里那个列表）。"""
    return {
        "session_id": session_id,
        "messages": [
            {"role": type(m).__name__, "content": m.content}
            for m in get_messages(session_id)
        ],
    }


@app.post("/api/reset")
def reset(req: ChatIn | None = None):
    session_id = (req.session_id if req else "default") or "default"
    with LOCK:
        SESSIONS.pop(session_id, None)
    return {"ok": True, "session_id": session_id}


# --------------------------------------------------------------------------- #
# 五、前端页面
# --------------------------------------------------------------------------- #
PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>本地聊天 · qwen3.5:9b</title>
<style>
  * { box-sizing: border-box; }
  :root { --line:#e5e7eb; --ink:#1f2937; --muted:#6b7280; --brand:#2563eb; }
  body { margin:0; height:100vh; display:flex; flex-direction:column;
         font:15px/1.75 "Microsoft YaHei", system-ui, sans-serif; background:#f5f6f8; color:var(--ink); }
  header { display:flex; align-items:center; gap:10px; padding:12px 20px; background:#fff;
           border-bottom:1px solid var(--line); }
  header h1 { font-size:15px; margin:0; font-weight:700; }
  .badge { font-size:12px; color:var(--muted); background:#f3f4f6; border-radius:999px; padding:2px 10px; }
  .badge.ok { color:#065f46; background:#d1fae5; }
  .badge.bad { color:#991b1b; background:#fee2e2; }
  header .spacer { flex:1; }
  header button { font:inherit; font-size:13px; padding:5px 12px; border:1px solid var(--line);
                  background:#fff; border-radius:8px; cursor:pointer; }
  main { flex:1; overflow-y:auto; padding:20px; }
  .thread { max-width:820px; margin:0 auto; display:flex; flex-direction:column; gap:14px; }
  .msg { display:flex; gap:10px; }
  .msg.user { flex-direction:row-reverse; }
  .who { flex:none; width:30px; height:30px; border-radius:50%; color:#fff; font-size:12px;
         display:grid; place-items:center; background:#0f766e; }
  .msg.user .who { background:var(--brand); }
  .bubble { max-width:82%; padding:10px 14px; border-radius:12px; background:#fff;
            border:1px solid var(--line); white-space:pre-wrap; word-break:break-word; }
  .msg.user .bubble { background:#eff6ff; border-color:#dbeafe; }
  .bubble:empty::after { content:"…"; color:#9ca3af; }
  footer { padding:12px 20px 18px; }
  .composer { max-width:820px; margin:0 auto; display:flex; gap:10px; background:#fff;
              border:1px solid var(--line); border-radius:14px; padding:8px 10px; }
  textarea { flex:1; border:0; outline:none; resize:none; font:inherit; background:transparent;
             max-height:120px; }
  .composer button { font:inherit; padding:8px 18px; border:0; border-radius:10px;
                     background:var(--brand); color:#fff; cursor:pointer; }
  .composer button:disabled { opacity:.45; cursor:not-allowed; }
  .tip { max-width:820px; margin:8px auto 0; font-size:12px; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>本地聊天 · qwen3.5:9b</h1>
  <span class="badge" id="health">检查模型…</span>
  <span class="badge" id="mode"></span>
  <span class="spacer"></span>
  <button id="clear">清空对话</button>
</header>

<main><div class="thread" id="thread">
  <div class="msg bot">
    <div class="who">AI</div>
    <div class="bubble">来了您呐！本机 qwen3.5:9b 在线，今儿想聊点啥？</div>
  </div>
</div></main>

<footer>
  <div class="composer">
    <textarea id="input" rows="1" placeholder="说点什么…（Enter 发送，Shift+Enter 换行）"></textarea>
    <button id="send">发送</button>
  </div>
  <div class="tip" id="tip">回答由本机模型生成；对话历史按 session_id 存在内存里</div>
</footer>

<script>
const thread = document.getElementById('thread');
const input  = document.getElementById('input');
const send   = document.getElementById('send');
const tip    = document.getElementById('tip');
const health = document.getElementById('health');
const mode   = document.getElementById('mode');

let sessionId = localStorage.getItem('chat-session') || ('s-' + Math.random().toString(36).slice(2, 10));
localStorage.setItem('chat-session', sessionId);

function add(role, text) {
  const row = document.createElement('div');
  row.className = 'msg ' + role;
  const who = document.createElement('div');
  who.className = 'who';
  who.textContent = role === 'user' ? '我' : 'AI';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text || '';
  row.append(who, bubble);
  thread.appendChild(row);
  scrollDown();
  return bubble;
}

function scrollDown() {
  const main = document.querySelector('main');
  main.scrollTop = main.scrollHeight;
}

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    if (d.ok) {
      health.className = 'badge ok';
      health.textContent = '模型就绪 · ' + d.model;
      mode.textContent = 'temperature=' + d.temperature + ' · max_tokens=' + d.max_tokens;
    } else {
      health.className = 'badge bad';
      health.textContent = '模型不可用';
      tip.textContent = (d.ollama || 'ollama 没起来') + '；模型列表：' + (d.models.join(', ') || '空');
    }
  } catch (e) {
    health.className = 'badge bad';
    health.textContent = '服务异常';
  }
}

async function ask() {
  const text = input.value.trim();
  if (!text || send.disabled) return;
  input.value = '';
  input.style.height = 'auto';
  add('user', text);
  const bubble = add('bot', '');
  send.disabled = true;
  tip.textContent = '模型思考中…';
  let acc = '';

  try {
    const resp = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });
    if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data:')) continue;
        const evt = JSON.parse(line.slice(5).trim());
        if (evt.type === 'delta') { acc += evt.text; bubble.textContent = acc; scrollDown(); }
        else if (evt.type === 'error') throw new Error(evt.message);
      }
    }
    if (!acc.trim()) bubble.textContent = '（模型这次没吐字，换个问法试试）';
    tip.textContent = '回答由本机 qwen3.5:9b 生成';
  } catch (e) {
    bubble.textContent = '出错了：' + e.message;
  } finally {
    send.disabled = false;
    input.focus();
  }
}

send.onclick = ask;
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
});
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 120) + 'px';
});
document.getElementById('clear').onclick = async () => {
  await fetch('/api/reset', { method: 'POST', headers: {'Content-Type':'application/json'},
                              body: JSON.stringify({ message: 'reset', session_id: sessionId }) });
  thread.innerHTML = '';
  add('bot', '得了，咱从头聊。');
};

checkHealth();
input.focus();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


if __name__ == "__main__":
    import uvicorn

    print("本地聊天  ->  http://127.0.0.1:8765/")
    print(f"  模型   : {MODEL}  @ {OPENAI_BASE}")
    print(f"  参数   : temperature={TEMPERATURE} top_p={TOP_P} max_tokens={MAX_TOKENS}")
    uvicorn.run(app, host="127.0.0.1", port=8765)
