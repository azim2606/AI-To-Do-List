#!/usr/bin/env python3
"""
AI-Powered Task Manager - Flask Backend (LLM + Rule-based)
----------------------------------------------------------
- To-Do List API (in-memory)
- Assistant endpoint /api/ai that converts natural language into a function call
  and executes it. Uses OpenAI if OPENAI_API_KEY is set; else uses a rule-based fallback.
- Mode endpoint /api/mode to reveal which brain is active.

Environment:
- OPENAI_API_KEY: if present, LLM mode is available
- OPENAI_MODEL: optional (default: gpt-4o-mini)

Run:
    pip install -r requirements.txt
    python app.py
"""
from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory
from dataclasses import dataclass, asdict
from threading import Lock
from typing import Dict, List
import os
import time
import re
import json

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

class RuleBrain:
    def parse(self, text: str) -> Dict:
        t = text.strip()
        if not t:
            raise ValueError("Empty message")
        low = t.lower()

        # View intent
        if any(k in low for k in ["show", "list", "view", "what do", "what's on", "whats on", "todo", "tasks"]):
            if any(k in low for k in ["add ", "create ", "new "]):
                pass
            else:
                return {"function": "viewTasks", "parameters": {}}

        # Complete intent
        if any(k in low for k in ["complete", "done", "finish", "mark as done", "mark done", "check off", "tick"]):
            task_id = self._extract_id(low)
            if task_id is None:
                raise ValueError("Missing task number to complete")
            return {"function": "completeTask", "parameters": {"task_id": task_id}}

        # Delete intent
        if any(k in low for k in ["delete", "remove", "trash", "get rid of", "discard", "clear task"]):
            task_id = self._extract_id(low)
            if task_id is None:
                raise ValueError("Missing task number to delete")
            return {"function": "deleteTask", "parameters": {"task_id": task_id}}

        # Add intent
        if any(low.startswith(k) for k in ["add", "create", "new ", "note ", "remember ", "put "] ) or "add " in low or "please add" in low or "remember to" in low:
            desc = self._extract_description(t)
            if not desc:
                raise ValueError("Missing task description to add")
            return {"function": "addTask", "parameters": {"description": desc}}

        # Quoted add fall-back
        q = self._extract_quotes(t)
        if q:
            return {"function": "addTask", "parameters": {"description": q}}

        if any(k in low for k in ["show me", "view my", "see my", "open my list"]):
            return {"function": "viewTasks", "parameters": {}}

        if len(t.split()) <= 6:
            return {"function": "addTask", "parameters": {"description": t}}

        return {"function": "viewTasks", "parameters": {}}

    def _extract_quotes(self, text: str) -> str | None:
        for pat in QUOTE_PATTERNS:
            m = pat.search(text)
            if m:
                return m.group(1).strip()
        return None

    def _extract_description(self, text: str) -> str:
        q = self._extract_quotes(text)
        if q:
            return q
        low = text.lower()
        prefixes = ["please ", "pls ", "kindly ", "can you ", "could you ", "would you ", "add ", "create ", "remember ", "note ", "put "]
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

    def _extract_id(self, low: str) -> int | None:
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

# ----------------------------------------------------------------------------
# LLM assistant (OpenAI) - JSON-only mapping
# ----------------------------------------------------------------------------
class LLMBrain:
    def __init__(self) -> None:
        from openai import OpenAI  # lazy import
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.system = (
            "You are an AI assistant for a To-Do List application. "
            "Your ONLY job is to output a JSON function call from this set:\n\n"
            "addTask(description: string)\n"
            "viewTasks()\n"
            "completeTask(task_id: int)\n"
            "deleteTask(task_id: int)\n\n"
            "Rules:\n"
            '- Respond with JSON ONLY like {"function":"...", "parameters":{...}}\n'
            "- Never add text outside JSON.\n"
            "- Map ordinals/cardinals to integers (first=1, second=2, ...).\n"
            "- If intent is view list -> viewTasks().\n"
            "- If mark done -> completeTask(task_id).\n"
            "- If remove -> deleteTask(task_id).\n"
            "- If add -> addTask(description) with trimmed, non-empty description.\n"
        )

    def parse(self, user_text: str) -> Dict:
        # Use Chat Completions to keep compatibility. Response MUST be JSON.
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system},
                {"role": "user", "content": user_text},
            ],
            temperature=0,
        )
        content = resp.choices[0].message.content or ""
        # Attempt to extract a JSON object
        text = content.strip()
        # If model wrapped JSON in backticks, strip them
        if text.startswith("```"):
            text = text.strip("`")
            # remove optional language hint like json\n
            if "\n" in text:
                text = text.split("\n", 1)[1]
        # Parse JSON
        try:
            data = json.loads(text)
            if not isinstance(data, dict) or "function" not in data or "parameters" not in data:
                raise ValueError("Invalid JSON shape")
            return data
        except Exception as e:
            raise ValueError(f"LLM did not return valid JSON: {e} :: {content!r}")

# ----------------------------------------------------------------------------
# Flask app setup
# ----------------------------------------------------------------------------
app = Flask(__name__, static_folder='.', static_url_path='')

def llm_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))

def active_mode() -> str:
    return "llm" if llm_available() else "rules"

# Prepare brains
rule_brain = RuleBrain()
llm_brain = None
if llm_available():
    try:
        llm_brain = LLMBrain()
    except Exception:
        # If init fails, stick to rules
        llm_brain = None

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

# Mode endpoint (for UI badge)
@app.get('/api/mode')
def get_mode():
    return jsonify({"mode": active_mode(), "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini") if active_mode()=="llm" else None})

# --------------------------- API: Tasks -------------------------------------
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

# --------------------------- API: Assistant ---------------------------------
@app.post('/api/ai')
def ai_route():
    data = request.get_json(silent=True) or {}
    message = (data.get('message') or '').strip()
    execute = bool(data.get('execute', True))

    if not message:
        return jsonify({'error': 'message is required'}), 400

    # Choose brain
    brain_used = "llm" if llm_brain is not None else "rules"

    try:
        if brain_used == "llm":
            decision = llm_brain.parse(message)
        else:
            decision = rule_brain.parse(message)
    except ValueError as e:
        return jsonify({'error': str(e), 'mode': brain_used}), 400

    result = None
    status = 200
    if execute:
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

    return jsonify({'mode': brain_used, 'decision': decision, 'executed': execute, 'result': result}), status

# ----------------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
