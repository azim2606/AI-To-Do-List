#!/usr/bin/env python3
"""
AI-Powered Task Manager - Flask Backend (LLM + Rule-based, Chatty UI)
--------------------------------------------------------------------
- To-Do List API (in-memory)
- Assistant endpoint /api/ai: conversational replies + optional action execution
  Uses OpenAI if OPENAI_API_KEY is set; else falls back to a rules engine.
- Mode endpoint /api/mode: which brain is active (no-store).

Env:
  OPENAI_API_KEY  (required for LLM mode)
  OPENAI_MODEL    (optional; defaults to gpt-3.5-turbo)

Run:
  pip install -r requirements.txt
  python app.py
"""
from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory, make_response
from dataclasses import dataclass, asdict
from threading import Lock
from typing import Dict, List
import os, time, re, json

# ----------------------------------------------------------------------------
# Data model & storage
# ----------------------------------------------------------------------------
@dataclass
class Task:
    id: int
    description: str
    completed: bool = False
    created_at: float = time.time()

class TaskStore:
    """Thread-safe in-memory task storage."""
    def __init__(self) -> None:
        self._lock = Lock()
        self._tasks: Dict[int, Task] = {}
        self._next_id = 1

    def add(self, description: str) -> Task:
        with self._lock:
            task = Task(id=self._next_id, description=description, completed=False, created_at=time.time())
            self._tasks[self._next_id] = task
            self._next_id += 1
            return task

    def all(self) -> List[Task]:
        with self._lock:
            return sorted(self._tasks.values(), key=lambda t: t.created_at)

    def complete(self, task_id: int) -> Task | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.completed = True
            return task

    def delete(self, task_id: int) -> bool:
        with self._lock:
            return self._tasks.pop(task_id, None) is not None

    def get(self, task_id: int) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

store = TaskStore()

# ----------------------------------------------------------------------------
# Rule-based assistant (fallback)
# ----------------------------------------------------------------------------
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
}
NUM_PATTERNS = [
    re.compile(r'#\s*(\d+)'),
    re.compile(r'\bid\s*(\d+)\b'),
    re.compile(r'\btask\s*(\d+)\b'),
    re.compile(r'\bitem\s*(\d+)\b'),
    re.compile(r'\bnumber\s*(\d+)\b'),
    re.compile(r'\b(\d+)\b'),
]
QUOTE_PATTERNS = [
    re.compile(r'"([^"]+)"'),
    re.compile(r"'([^']+)'"),
    re.compile(r'‘([^’]+)’'),
    re.compile(r'“([^”]+)”'),
]

def _extract_id(low: str) -> int | None:
    for word, num in ORDINALS.items():
        if re.search(rf'\b{word}\b', low):
            return num
    for pat in NUM_PATTERNS:
        m = pat.search(low)
        if m:
            try:
                return int(m.group(1))
            except:
                continue
    return None

def _extract_quotes(text: str) -> str | None:
    for pat in QUOTE_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return None

def _extract_description(text: str) -> str:
    q = _extract_quotes(text)
    if q:
        return q
    low = text.lower()
    prefixes = ["please ", "pls ", "kindly ", "can you ", "could you ", "would you ",
                "add ", "create ", "remember ", "note ", "put "]
    cleaned = low
    for p in prefixes:
        if cleaned.startswith(p):
            cleaned = cleaned[len(p):]
    cleaned = re.sub(r'\s+to (my|the) list$', '', cleaned).strip()
    cleaned = re.sub(r'^(task|todo)\s*[:\-]\s*', '', cleaned).strip()
    start_idx = text.lower().find(cleaned)
    if start_idx != -1:
        candidate = text[start_idx:start_idx+len(cleaned)].strip()
    else:
        candidate = cleaned.strip()
    return candidate

class RuleBrain:
    """Maps NL → {function, parameters} or returns None for pure chat."""
    def parse(self, text: str) -> Dict | None:
        t = text.strip()
        if not t:
            raise ValueError("Empty message")
        low = t.lower()

        # Conversational (no action)
        if re.search(r'\b(hi|hello|hey|good (morning|afternoon|evening))\b', low):
            return None
        if "what can you do" in low or "help" in low:
            return None

        # View
        if any(k in low for k in ["show", "list", "view", "todo", "tasks", "what do i have"]):
            if any(k in low for k in ["add ", "create ", "new "]):  # avoid "show and add"
                pass
            else:
                return {"function": "viewTasks", "parameters": {}}

        # Complete
        if any(k in low for k in ["complete", "done", "finish", "mark as done", "mark done", "check off", "tick"]):
            task_id = _extract_id(low)
            if task_id is None:
                raise ValueError("Missing task number to complete")
            return {"function": "completeTask", "parameters": {"task_id": task_id}}

        # Delete
        if any(k in low for k in ["delete", "remove", "trash", "get rid of", "discard", "clear task"]):
            task_id = _extract_id(low)
            if task_id is None:
                raise ValueError("Missing task number to delete")
            return {"function": "deleteTask", "parameters": {"task_id": task_id}}

        # Add
        if any(low.startswith(k) for k in ["add", "create", "new ", "note ", "remember ", "put "]) or \
           "add " in low or "please add" in low or "remember to" in low:
            desc = _extract_description(t)
            if not desc:
                raise ValueError("Missing task description to add")
            return {"function": "addTask", "parameters": {"description": desc}}

        # Quoted-only add
        q = _extract_quotes(t)
        if q:
            return {"function": "addTask", "parameters": {"description": q}}

        # Short message → likely add description
        if len(t.split()) <= 3 and not re.search(r'\b(delete|remove|done|complete|show|list|view)\b', low):
            return {"function": "addTask", "parameters": {"description": t}}

        # Default to view
        return {"function": "viewTasks", "parameters": {}}

# ----------------------------------------------------------------------------
# LLM assistant (OpenAI) - JSON-only with fallback
# ----------------------------------------------------------------------------
class LLMBrain:
    def __init__(self) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")
        self.system = (
            "You output ONLY one JSON object with a function call from:\n"
            "addTask(description: string)\nviewTasks()\ncompleteTask(task_id: int)\ndeleteTask(task_id: int)\n"
            'Format: {"function":"...","parameters":{...}}'
        )

    def parse(self, user_text: str) -> dict | None:
        # Filter conversational greetings/help → None (let server craft reply)
        if re.search(r'\b(hi|hello|hey|good (morning|afternoon|evening))\b', user_text.lower()) or \
           ("what can you do" in user_text.lower() or "help" in user_text.lower()):
            return None
        # JSON mode
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system},
                          {"role": "user", "content": user_text}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = (resp.choices[0].message.content or "").strip()
            data = json.loads(content)
            if not isinstance(data, dict) or "function" not in data or "parameters" not in data:
                raise ValueError("Invalid JSON shape")
            return data
        except Exception:
            # Fallback: normal completion then extract JSON object
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system},
                          {"role": "user", "content": user_text}],
                temperature=0,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text.startswith("```"):
                text = text.strip("`")
                if "\n" in text:
                    text = text.split("\n", 1)[1].strip()
            start = text.find("{"); end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise ValueError(f"LLM did not return JSON: {text!r}")
            data = json.loads(text[start:end+1])
            if not isinstance(data, dict) or "function" not in data or "parameters" not in data:
                raise ValueError(f"Invalid JSON shape: {data!r}")
            return data

# ----------------------------------------------------------------------------
# Flask app
# ----------------------------------------------------------------------------
app = Flask(__name__, static_folder='.', static_url_path='')

def llm_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))

rule_brain = RuleBrain()
llm_brain = None
if llm_available():
    try:
        llm_brain = LLMBrain()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("LLM init failed:", e)
        llm_brain = None

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

@app.get('/api/mode')
def get_mode():
    mode = "llm" if (llm_brain is not None) else "rules"
    model = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo") if mode == "llm" else None
    resp = make_response(jsonify({"mode": mode, "model": model}))
    resp.headers["Cache-Control"] = "no-store"
    return resp

# --------------------------- Tasks API --------------------------------------
@app.post('/api/tasks')
def create_task():
    data = request.get_json(silent=True) or {}
    description = (data.get('description') or '').strip()
    if not description:
        return jsonify({'error': 'description is required'}), 400
    task = store.add(description)
    return jsonify(asdict(task)), 201

@app.get('/api/tasks')
def list_tasks():
    tasks = [asdict(t) for t in store.all()]
    return jsonify(tasks), 200

@app.patch('/api/tasks/<int:task_id>/complete')
def complete_task(task_id: int):
    task = store.complete(task_id)
    if not task:
        return jsonify({'error': f'task {task_id} not found'}), 404
    return jsonify(asdict(task)), 200

@app.delete('/api/tasks/<int:task_id>')
def delete_task(task_id: int):
    ok = store.delete(task_id)
    if not ok:
        return jsonify({'error': f'task {task_id} not found'}), 404
    return ('', 204)

# --------------------------- Assistant API ----------------------------------
def _friendly_reply(decision: dict | None, result, message: str) -> str:
    """Generate a chatty response matching the screenshot style."""
    low = message.lower()
    # greetings / help
    if decision is None:
        if re.search(r'\b(hi|hello|hey|good (morning|afternoon|evening))\b', low):
            return "Good morning! How can I assist you today?"
        if "what can you do" in low or "help" in low:
            return ('AI: "I can help you manage your tasks. You can ask me to add, '
                    'complete, or delete tasks from your to-do list. You can also '
                    'ask me to show you all your tasks."')
        return "I'm here to help with your tasks. Try: add \"buy milk\" or show my list."

    fn = decision.get("function")
    p = decision.get("parameters", {})
    if fn == "addTask":
        return f'Added: {p.get("description","(no description)")} 👍'
    if fn == "viewTasks":
        count = len(result or [])
        return f"Here are your tasks ({count})."
    if fn == "completeTask":
        return f"Completed task #{p.get('task_id')} ✅"
    if fn == "deleteTask":
        return f"Deleted task #{p.get('task_id')} 🗑"
    return "Done."

@app.post('/api/ai')
def ai_route():
    data = request.get_json(silent=True) or {}
    message = (data.get('message') or '').strip()
    execute = bool(data.get('execute', True))
    if not message:
        return jsonify({'error': 'message is required'}), 400

    # Parse with chosen brain
    try:
        if llm_brain is not None:
            decision = llm_brain.parse(message)  # may be None for greetings/help
            brain_used = "llm"
        else:
            decision = rule_brain.parse(message)  # may be None
            brain_used = "rules"
    except Exception as e:
        return jsonify({'error': str(e), 'mode': brain_used}), 400

    # Execute if we have an action
    result = None
    status = 200
    if execute and decision:
        fn = decision.get('function')
        params = decision.get('parameters', {})
        if fn == 'addTask':
            desc = (params.get('description') or '').strip()
            if not desc:
                return jsonify({'error': 'description is required', 'mode': brain_used}), 400
            result = asdict(store.add(desc))
            status = 201
        elif fn == 'viewTasks':
            result = [asdict(t) for t in store.all()]
            status = 200
        elif fn == 'completeTask':
            tid = params.get('task_id')
            if not isinstance(tid, int) or tid <= 0:
                return jsonify({'error': 'valid task_id required', 'mode': brain_used}), 400
            task = store.complete(tid)
            if not task:
                return jsonify({'error': f'task {tid} not found', 'mode': brain_used}), 404
            result = asdict(task)
            status = 200
        elif fn == 'deleteTask':
            tid = params.get('task_id')
            if not isinstance(tid, int) or tid <= 0:
                return jsonify({'error': 'valid task_id required', 'mode': brain_used}), 400
            ok = store.delete(tid)
            if not ok:
                return jsonify({'error': f'task {tid} not found', 'mode': brain_used}), 404
            result = {'deleted': tid}
            status = 200

    reply = _friendly_reply(decision, result, message)
    return jsonify({'mode': brain_used, 'decision': decision, 'executed': bool(execute and decision),
                    'result': result, 'reply': reply}), status

# ----------------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
