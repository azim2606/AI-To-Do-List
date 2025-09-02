#!/usr/bin/env python3
"""
AI Task Manager — Due dates, Priorities, Drag-to-reorder, NL dates
------------------------------------------------------------------
Adds:
- due dates (natural-language parsing: "next Friday 9am")
- priorities (1=low, 2=normal, 3=high)
- drag-to-reorder with persistent 'order'
- quick filters in UI (today / this week)

Env:
  OPENAI_API_KEY  (optional; enables LLM mode)
  OPENAI_MODEL    (optional; default: gpt-3.5-turbo)

Run:
  pip install -r requirements.txt
  python app.py
"""
from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory, make_response
from dataclasses import dataclass, asdict, field
from threading import Lock
from typing import Dict, List, Optional
from datetime import datetime, timezone
import os, time, re, json

# Natural-language date parser
from dateparser.search import search_dates
import dateparser

TZ_NAME = os.environ.get("APP_TIMEZONE", "Asia/Brunei")

# ----------------------------------------------------------------------------
# Data model & storage (in-memory; swap with SQLite later if you want)
# ----------------------------------------------------------------------------
@dataclass
class Task:
    id: int
    description: str
    completed: bool = False
    created_at: float = field(default_factory=lambda: time.time())
    due_at: Optional[float] = None          # unix ts (seconds) or None
    priority: int = 2                       # 1=low, 2=normal, 3=high
    order: int = 0                          # manual ordering asc

class TaskStore:
    """Thread-safe in-memory task storage with order, due, priority."""
    def __init__(self) -> None:
        self._lock = Lock()
        self._tasks: Dict[int, Task] = {}
        self._next_id = 1
        self._next_order = 1

    def add(self, description: str, *, due_at: Optional[float] = None, priority: int = 2) -> Task:
        with self._lock:
            t = Task(
                id=self._next_id,
                description=description,
                completed=False,
                created_at=time.time(),
                due_at=due_at,
                priority=max(1, min(3, int(priority or 2))),
                order=self._next_order,
            )
            self._tasks[self._next_id] = t
            self._next_id += 1
            self._next_order += 1
            return t

    def all(self) -> List[Task]:
        with self._lock:
            # Always return in manual order
            return sorted(self._tasks.values(), key=lambda t: (t.order, t.created_at))

    def complete(self, task_id: int) -> Optional[Task]:
        with self._lock:
            t = self._tasks.get(task_id)
            if t:
                t.completed = True
            return t

    def update(self, task_id: int, *, description=None, due_at=None, priority=None, order=None) -> Optional[Task]:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t:
                return None
            if description is not None: t.description = description
            if due_at is not None: t.due_at = due_at
            if priority is not None: t.priority = max(1, min(3, int(priority)))
            if order is not None: t.order = int(order)
            return t

    def delete(self, task_id: int) -> bool:
        with self._lock:
            return self._tasks.pop(task_id, None) is not None

    def reorder(self, id_list: List[int]):
        with self._lock:
            # Assign new order only for ids supplied, in that sequence.
            # Others keep relative order but are placed after.
            seen = set()
            cur = 1
            for tid in id_list:
                if tid in self._tasks and tid not in seen:
                    self._tasks[tid].order = cur
                    cur += 1
                    seen.add(tid)
            # Append missing tasks in their current order
            for t in sorted(self._tasks.values(), key=lambda x: x.order):
                if t.id not in seen:
                    t.order = cur
                    cur += 1

store = TaskStore()

# ----------------------------------------------------------------------------
# Helpers: NL date & priority parsing
# ----------------------------------------------------------------------------
PRIORITY_MAP = {
    "low": 1, "p3": 1, "lowest": 1,
    "normal": 2, "medium": 2, "p2": 2, "default": 2,
    "high": 3, "urgent": 3, "p1": 3, "highest": 3,
}

def parse_priority(text: str) -> Optional[int]:
    low = text.lower()
    for key, val in PRIORITY_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", low):
            return val
    return None

def parse_due_phrase(text: str) -> (str, Optional[float]):
    """
    Find a future-ish date phrase in text and return (text_without_phrase, due_ts)
    """
    settings = {
        "TIMEZONE": TZ_NAME,
        "RETURN_AS_TIMEZONE_AWARE": False,
        "PREFER_DATES_FROM": "future",
        "RELATIVE_BASE": datetime.now(),
    }
    matches = search_dates(text, settings=settings) or []
    # Pick the first match that is not in the far past
    due_dt = None
    chunk = None
    now = datetime.now()
    for phrase, dt in matches:
        if isinstance(dt, datetime):
            # Accept if same day or in the future
            if dt >= now or (now.date() == dt.date()):
                due_dt = dt
                chunk = phrase
                break
    if not due_dt:
        return text, None
    # Remove the matched phrase from the description (first occurrence only)
    cleaned = re.sub(re.escape(chunk), "", text, count=1, flags=re.IGNORECASE).strip()
    return cleaned if cleaned else text, float(due_dt.timestamp())

def to_dict(t: Task) -> dict:
    return {
        "id": t.id,
        "description": t.description,
        "completed": t.completed,
        "created_at": t.created_at,
        "due_at": t.due_at,
        "priority": t.priority,
        "order": t.order,
    }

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

def _extract_id(low: str) -> Optional[int]:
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

def _extract_quotes(text: str) -> Optional[str]:
    for pat in QUOTE_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return None

def _extract_description(text: str) -> str:
    q = _extract_quotes(text)
    if q: return q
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
    return text[start_idx:start_idx+len(cleaned)].strip() if start_idx != -1 else cleaned

class RuleBrain:
    def parse(self, text: str) -> Dict | None:
        t = text.strip()
        if not t: raise ValueError("Empty message")
        low = t.lower()

        # greetings/help: no function
        if re.search(r'\b(hi|hello|hey|good (morning|afternoon|evening))\b', low) or \
           ("what can you do" in low or "help" in low):
            return None

        # view
        if any(k in low for k in ["show", "list", "view", "todo", "tasks", "what do i have"]):
            if any(k in low for k in ["add ", "create ", "new "]): pass
            else: return {"function": "viewTasks", "parameters": {}}

        # complete
        if any(k in low for k in ["complete", "done", "finish", "mark as done", "mark done", "check off", "tick"]):
            task_id = _extract_id(low)
            if task_id is None: raise ValueError("Missing task number to complete")
            return {"function": "completeTask", "parameters": {"task_id": task_id}}

        # delete
        if any(k in low for k in ["delete", "remove", "trash", "get rid of", "discard", "clear task"]):
            task_id = _extract_id(low)
            if task_id is None: raise ValueError("Missing task number to delete")
            return {"function": "deleteTask", "parameters": {"task_id": task_id}}

        # add (with NL due + priority)
        if any(low.startswith(k) for k in ["add", "create", "new ", "note ", "remember ", "put "]) or \
           "add " in low or "please add" in low or "remember to" in low or _extract_quotes(t):
            desc = _extract_description(t)
            # try NL due + prio from the same phrase
            cleaned, due_ts = parse_due_phrase(desc)
            prio = parse_priority(desc)
            params: Dict = {"description": cleaned}
            if prio: params["priority"] = prio
            if due_ts: params["due"] = "epoch:" + str(int(due_ts))  # hint to backend
            return {"function": "addTask", "parameters": params}

        # short unknown → add
        if len(t.split()) <= 3 and not re.search(r'\b(delete|remove|done|complete|show|list|view)\b', low):
            cleaned, due_ts = parse_due_phrase(t)
            params: Dict = {"description": cleaned}
            if due_ts: params["due"] = "epoch:" + str(int(due_ts))
            return {"function": "addTask", "parameters": params}

        # default
        return {"function": "viewTasks", "parameters": {}}

# ----------------------------------------------------------------------------
# LLM assistant (optional) — JSON-only format, now with optional due/priority
# ----------------------------------------------------------------------------
class LLMBrain:
    def __init__(self) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")
        self.system = (
            "You output ONLY one JSON object calling exactly one of:\n"
            "addTask(description: string, due?: string, priority?: string|int)\n"
            "viewTasks()\n"
            "completeTask(task_id: int)\n"
            "deleteTask(task_id: int)\n"
            'Format: {"function":"...","parameters":{...}}. '
            "If the user mentions dates like 'next Friday 9am', include a 'due' string. "
            "Priority words: low/normal/high or p3/p2/p1."
        )

    def parse(self, user_text: str) -> dict | None:
        low = user_text.lower()
        if re.search(r'\b(hi|hello|hey|good (morning|afternoon|evening))\b', low) or \
           ("what can you do" in low or "help" in low):
            return None
        # Try JSON-mode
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
            # Fallback: parse from plain response
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system},
                          {"role": "user", "content": user_text}],
                temperature=0,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text.startswith("```"):
                text = text.strip("`"); 
                if "\n" in text: text = text.split("\n", 1)[1].strip()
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

    due_at = None
    # Accept either 'due' (NL) or 'due_at' (ISO/epoch)
    if data.get("due"):
        s = str(data["due"])
        if s.startswith("epoch:"):
            try: due_at = float(s.split(":",1)[1])
            except: due_at = None
        else:
            _, due_at = parse_due_phrase(s)
    elif data.get("due_at"):
        s = str(data["due_at"])
        # try epoch
        try:
            due_at = float(s)
        except:
            # try ISO
            try:
                dt = dateparser.parse(s)
                if dt: due_at = dt.timestamp()
            except: pass

    # priority
    prio = data.get("priority")
    if isinstance(prio, str):
        prio = parse_priority(prio) or 2
    elif isinstance(prio, (int, float)):
        prio = int(prio)
    else:
        prio = 2

    t = store.add(description, due_at=due_at, priority=prio)
    return jsonify(to_dict(t)), 201

@app.get('/api/tasks')
def list_tasks():
    tasks = [to_dict(t) for t in store.all()]
    resp = make_response(jsonify(tasks))
    resp.headers['Cache-Control'] = 'no-store'
    return resp, 200

@app.patch('/api/tasks/<int:task_id>/complete')
def complete_task(task_id: int):
    t = store.complete(task_id)
    if not t:
        return jsonify({'error': f'task {task_id} not found'}), 404
    return jsonify(to_dict(t)), 200

@app.patch('/api/tasks/<int:task_id>')
def update_task(task_id: int):
    data = request.get_json(silent=True) or {}
    desc = data.get('description')
    due_at = None
    if 'due' in data and data['due'] is not None:
        s = str(data['due'])
        if s.startswith("epoch:"):
            try: due_at = float(s.split(":",1)[1])
            except: due_at = None
        else:
            _, due_at = parse_due_phrase(s)
    elif 'due_at' in data and data['due_at'] is not None:
        s = str(data['due_at'])
        try:
            due_at = float(s)
        except:
            try:
                dt = dateparser.parse(s)
                if dt: due_at = dt.timestamp()
            except: pass
    prio = data.get('priority')
    if isinstance(prio, str): prio = parse_priority(prio)
    t = store.update(task_id, description=desc, due_at=due_at if ('due' in data or 'due_at' in data) else None, priority=prio)
    if not t:
        return jsonify({'error': f'task {task_id} not found'}), 404
    return jsonify(to_dict(t)), 200

@app.post('/api/tasks/reorder')
def reorder_tasks():
    data = request.get_json(silent=True) or {}
    order = data.get('order')
    if not isinstance(order, list) or not all(isinstance(x, int) for x in order):
        return jsonify({'error': 'order must be a list of task IDs'}), 400
    store.reorder(order)
    return jsonify({'ok': True}), 200

@app.delete('/api/tasks/<int:task_id>')
def delete_task(task_id: int):
    ok = store.delete(task_id)
    if not ok:
        return jsonify({'error': f'task {task_id} not found'}), 404
    return ('', 204)

# --------------------------- Assistant API ----------------------------------
def _friendly_reply(decision: dict | None, result, message: str) -> str:
    low = message.lower()
    if decision is None:
        if re.search(r'\b(hi|hello|hey|good (morning|afternoon|evening))\b', low):
            return "Hi! I can add tasks (with due dates), mark done, delete, or list them."
        if "what can you do" in low or "help" in low:
            return 'Try: add "pay rent next Friday 9am" high priority'
        return "Tell me a task, e.g. add “buy milk tomorrow”."
    fn = decision.get("function")
    p = decision.get("parameters", {})
    if fn == "addTask":
        extra = []
        if p.get("priority"): extra.append(f'priority={p["priority"]}')
        if p.get("due"): extra.append(f'due={p["due"]}')
        return "Added task." + (f" ({', '.join(extra)})" if extra else "")
    if fn == "viewTasks": return "Here’s your list."
    if fn == "completeTask": return f"Completed #{p.get('task_id')}."
    if fn == "deleteTask": return f"Deleted #{p.get('task_id')}."
    return "Done."

@app.post('/api/ai')
def ai_route():
    data = request.get_json(silent=True) or {}
    message = (data.get('message') or '').strip()
    execute = bool(data.get('execute', True))
    if not message:
        return jsonify({'error': 'message is required'}), 400

    try:
        if llm_brain is not None:
            decision = llm_brain.parse(message)  # may be None
            brain_used = "llm"
        else:
            decision = rule_brain.parse(message)
            brain_used = "rules"
    except Exception as e:
        return jsonify({'error': str(e), 'mode': brain_used}), 400

    result = None
    status = 200
    if execute and decision:
        fn = decision.get('function')
        params = decision.get('parameters', {})

        if fn == 'addTask':
            desc = (params.get('description') or '').strip()
            if not desc:
                return jsonify({'error': 'description is required', 'mode': brain_used}), 400

            # priority
            prio = params.get('priority')
            if isinstance(prio, str): prio = parse_priority(prio)
            if prio is None: prio = parse_priority(message) or parse_priority(desc) or 2

            # due date
            due_ts = None
            if params.get('due'):
                s = str(params['due'])
                if s.startswith("epoch:"):
                    try: due_ts = float(s.split(":",1)[1])
                    except: due_ts = None
                else:
                    _, due_ts = parse_due_phrase(s)
            else:
                # derive from description if present
                desc, due_ts = parse_due_phrase(desc)

            t = store.add(desc, due_at=due_ts, priority=prio)
            result = to_dict(t)
            status = 201

        elif fn == 'viewTasks':
            result = [to_dict(t) for t in store.all()]
            status = 200

        elif fn == 'completeTask':
            tid = params.get('task_id')
            if not isinstance(tid, int) or tid <= 0:
                return jsonify({'error': 'valid task_id required', 'mode': brain_used}), 400
            t = store.complete(tid)
            if not t:
                return jsonify({'error': f'task {tid} not found', 'mode': brain_used}), 404
            result = to_dict(t)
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
