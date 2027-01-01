import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Optional
from .config import DB_PATH


class Database:
    def __init__(self, db_path=DB_PATH):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS messages (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata_json TEXT DEFAULT '{}',
                        created_at REAL NOT NULL,
                        FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS tasks (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT,
                        goal TEXT NOT NULL,
                        status TEXT NOT NULL,
                        plan_json TEXT DEFAULT '{}',
                        current_step INTEGER DEFAULT 0,
                        error TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS task_steps (
                        id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        action_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        result_json TEXT DEFAULT '{}',
                        created_at REAL NOT NULL,
                        FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS task_checkpoints (
                        id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        agent_state TEXT NOT NULL,
                        execution_mode TEXT NOT NULL,
                        completed_steps_json TEXT DEFAULT '[]',
                        reason TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY,
                        value_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS audit_log (
                        id TEXT PRIMARY KEY,
                        event_type TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        details_json TEXT DEFAULT '{}',
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS memory (
                        id TEXT PRIMARY KEY,
                        content TEXT NOT NULL,
                        tags TEXT DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS goals (
                        id TEXT PRIMARY KEY,
                        original_request TEXT NOT NULL,
                        normalized_objective TEXT NOT NULL,
                        execution_mode TEXT NOT NULL DEFAULT 'normal',
                        state TEXT NOT NULL DEFAULT 'idle',
                        task_id TEXT,
                        predicates_json TEXT DEFAULT '[]',
                        progress_json TEXT DEFAULT '[]',
                        budget_json TEXT DEFAULT '{}',
                        actions_executed INTEGER DEFAULT 0,
                        replan_attempts INTEGER DEFAULT 0,
                        recovery_attempts INTEGER DEFAULT 0,
                        current_action_json TEXT DEFAULT 'null',
                        current_observation_json TEXT DEFAULT 'null',
                        evidence_json TEXT DEFAULT '[]',
                        error TEXT DEFAULT '',
                        stop_reason TEXT DEFAULT '',
                        resumable INTEGER DEFAULT 0,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS goal_checkpoints (
                        id TEXT PRIMARY KEY,
                        goal_id TEXT NOT NULL,
                        state TEXT NOT NULL,
                        task_id TEXT,
                        actions_executed INTEGER DEFAULT 0,
                        replan_attempts INTEGER DEFAULT 0,
                        recovery_attempts INTEGER DEFAULT 0,
                        predicates_json TEXT DEFAULT '[]',
                        progress_json TEXT DEFAULT '[]',
                        reason TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        FOREIGN KEY(goal_id) REFERENCES goals(id) ON DELETE CASCADE
                    );
                    """
                )
                conn.commit()
                self._migrate_schema(conn)
            finally:
                conn.close()

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Safely apply additive column migrations without losing existing task or audit data."""
        existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)").fetchall()}
        migrations = [
            ("execution_mode", "TEXT DEFAULT 'normal'"),
            ("agent_state", "TEXT DEFAULT 'idle'"),
            ("recovery_attempts", "INTEGER DEFAULT 0"),
            ("replan_attempts", "INTEGER DEFAULT 0"),
            ("last_safe_state", "TEXT DEFAULT 'idle'"),
            ("last_checkpoint_at", "REAL DEFAULT 0"),
        ]
        with conn:
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE tasks ADD COLUMN {col_name} {col_def}")

    @staticmethod
    def _strip_sensitive(obj: Any) -> Any:
        """Ensure screenshot base64 and secrets are never persisted in task records or checkpoints."""
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in ("image_base64", "api_key", "password", "secret", "token"):
                    continue
                out[k] = Database._strip_sensitive(v)
            return out
        if isinstance(obj, list):
            return [Database._strip_sensitive(x) for x in obj]
        return obj

    def create_conversation(self, title: str = "New Chat") -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = time.time()
        with self._lock:
            conn = self._conn()
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, title, now, now),
            )
            conn.commit()
            conn.close()
        return {"id": cid, "title": title, "created_at": now, "updated_at": now}

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 100"
            ).fetchall()
            conn.close()
        return [dict(r) for r in rows]

    def add_message(
        self, conversation_id: str, role: str, content: str, metadata: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        now = time.time()
        meta = json.dumps(metadata or {})
        with self._lock:
            conn = self._conn()
            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (mid, conversation_id, role, content, meta, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            conn.commit()
            conn.close()
        return {
            "id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "metadata": metadata or {},
            "created_at": now,
        }

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    def create_task(
        self,
        goal: str,
        conversation_id: Optional[str] = None,
        plan: Optional[dict[str, Any]] = None,
        execution_mode: str = "normal",
    ) -> dict[str, Any]:
        tid = str(uuid.uuid4())
        now = time.time()
        clean_plan = self._strip_sensitive(plan or {})
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(
                        """INSERT INTO tasks
                        (id, conversation_id, goal, status, plan_json, current_step, error,
                         execution_mode, agent_state, recovery_attempts, replan_attempts,
                         last_safe_state, last_checkpoint_at, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            tid, conversation_id, goal, "pending", json.dumps(clean_plan), 0, "",
                            execution_mode, "idle", 0, 0, "idle", 0.0, now, now,
                        ),
                    )
            finally:
                conn.close()
        return {
            "id": tid,
            "conversation_id": conversation_id,
            "goal": goal,
            "status": "pending",
            "plan": clean_plan,
            "current_step": 0,
            "error": "",
            "execution_mode": execution_mode,
            "agent_state": "idle",
            "recovery_attempts": 0,
            "replan_attempts": 0,
            "last_safe_state": "idle",
            "last_checkpoint_at": 0.0,
            "created_at": now,
            "updated_at": now,
        }

    def save_checkpoint(
        self,
        task_id: str,
        step_index: int,
        agent_state: str,
        execution_mode: str,
        completed_steps: list[int],
        reason: str = "",
    ) -> dict[str, Any]:
        """Atomically persist a task checkpoint and update the task's last_safe_state/last_checkpoint_at."""
        cp_id = str(uuid.uuid4())
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(
                        """INSERT INTO task_checkpoints
                        (id, task_id, step_index, agent_state, execution_mode, completed_steps_json, reason, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (cp_id, task_id, int(step_index), agent_state, execution_mode, json.dumps(completed_steps), reason, now),
                    )
                    conn.execute(
                        "UPDATE tasks SET last_safe_state = ?, last_checkpoint_at = ?, agent_state = ?, updated_at = ? WHERE id = ?",
                        (agent_state, now, agent_state, now, task_id),
                    )
            finally:
                conn.close()
        return {
            "id": cp_id,
            "task_id": task_id,
            "step_index": int(step_index),
            "agent_state": agent_state,
            "execution_mode": execution_mode,
            "completed_steps": completed_steps,
            "reason": reason,
            "created_at": now,
        }

    def get_checkpoints(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT * FROM task_checkpoints WHERE task_id = ? ORDER BY created_at DESC LIMIT 50",
                (task_id,),
            ).fetchall()
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["completed_steps"] = json.loads(d.pop("completed_steps_json") or "[]")
            out.append(d)
        return out

    def mark_interrupted_tasks(self) -> list[dict[str, Any]]:
        """On startup, mark unfinished active tasks as 'interrupted' without ever auto-executing them."""
        now = time.time()
        interrupted: list[dict[str, Any]] = []
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    rows = conn.execute(
                        "SELECT * FROM tasks WHERE status IN ('running', 'awaiting_approval')"
                    ).fetchall()
                    for r in rows:
                        conn.execute(
                            "UPDATE tasks SET status = 'interrupted', agent_state = 'idle', error = ?, updated_at = ? WHERE id = ?",
                            ("Interrupted by application restart; explicit user resume required.", now, r["id"]),
                        )
                        interrupted.append({"id": r["id"], "goal": r["goal"], "current_step": r["current_step"]})
            finally:
                conn.close()
        if interrupted:
            self.log_audit(
                "startup_interrupted_tasks",
                f"Marked {len(interrupted)} unfinished task(s) as interrupted on startup.",
                {"task_ids": [t["id"] for t in interrupted]},
            )
        return interrupted

    def list_resumable_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status IN ('interrupted', 'paused', 'awaiting_approval', 'failed') ORDER BY updated_at DESC LIMIT 50"
            ).fetchall()
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["plan"] = json.loads(d.pop("plan_json") or "{}")
            steps = d["plan"].get("steps", [])
            if int(d.get("current_step", 0)) < len(steps):
                out.append(d)
        return out

    def update_task(self, task_id: str, **kwargs: Any) -> None:
        if not kwargs:
            return
        fields = []
        vals = []
        for k, v in kwargs.items():
            if k == "plan":
                fields.append("plan_json = ?")
                vals.append(json.dumps(v))
            else:
                fields.append(f"{k} = ?")
                vals.append(v)
        fields.append("updated_at = ?")
        vals.append(time.time())
        vals.append(task_id)
        with self._lock:
            conn = self._conn()
            conn.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?", tuple(vals))
            conn.commit()
            conn.close()

    def get_task(self, task_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            steps = conn.execute(
                "SELECT * FROM task_steps WHERE task_id = ? ORDER BY step_index ASC", (task_id,)
            ).fetchall()
            conn.close()
        if not row:
            return None
        d = dict(row)
        d["plan"] = json.loads(d.pop("plan_json") or "{}")
        d["steps"] = [
            {
                "id": s["id"],
                "step_index": s["step_index"],
                "action": json.loads(s["action_json"]),
                "status": s["status"],
                "result": json.loads(s["result_json"]),
                "created_at": s["created_at"],
            }
            for s in steps
        ]
        return d

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute("SELECT * FROM tasks ORDER BY updated_at DESC LIMIT 100").fetchall()
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["plan"] = json.loads(d.pop("plan_json") or "{}")
            out.append(d)
        return out

    def add_task_step(
        self, task_id: str, step_index: int, action: dict[str, Any], status: str, result: dict[str, Any]
    ) -> None:
        sid = str(uuid.uuid4())
        clean_action = self._strip_sensitive(action)
        clean_result = self._strip_sensitive(result)
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO task_steps (id, task_id, step_index, action_json, status, result_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (sid, task_id, step_index, json.dumps(clean_action), status, json.dumps(clean_result), time.time()),
                    )
            finally:
                conn.close()

    def save_setting(self, key: str, value: Any) -> None:
        with self._lock:
            conn = self._conn()
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value_json) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            conn.commit()
            conn.close()

    def load_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            conn = self._conn()
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
            conn.close()
        if not row:
            return default
        return json.loads(row["value_json"])

    def log_audit(self, event_type: str, summary: str, details: Optional[dict[str, Any]] = None) -> None:
        aid = str(uuid.uuid4())
        with self._lock:
            conn = self._conn()
            conn.execute(
                "INSERT INTO audit_log (id, event_type, summary, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (aid, event_type, summary, json.dumps(details or {}), time.time()),
            )
            conn.commit()
            conn.close()

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json") or "{}")
            out.append(d)
        return out

    def clear_memory(self) -> None:
        with self._lock:
            conn = self._conn()
            conn.execute("DELETE FROM memory")
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM conversations")
            conn.commit()
            conn.close()

    def _hydrate_goal(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["predicates"] = json.loads(d.pop("predicates_json") or "[]")
        d["progress"] = json.loads(d.pop("progress_json") or "[]")
        d["budget"] = json.loads(d.pop("budget_json") or "{}")
        d["current_action"] = json.loads(d.pop("current_action_json") or "null")
        d["current_observation"] = json.loads(d.pop("current_observation_json") or "null")
        d["evidence"] = json.loads(d.pop("evidence_json") or "[]")
        d["resumable"] = bool(d.get("resumable", 0))
        return d

    def create_goal(
        self,
        original_request: str,
        normalized_objective: str,
        execution_mode: str,
        predicates: list[dict[str, Any]],
        progress: list[dict[str, Any]],
        budget: dict[str, Any],
        state: str = "idle",
    ) -> dict[str, Any]:
        gid = str(uuid.uuid4())
        now = time.time()
        clean_preds = self._strip_sensitive(predicates)
        clean_prog = self._strip_sensitive(progress)
        clean_budget = self._strip_sensitive(budget)
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(
                        """INSERT INTO goals
                        (id, original_request, normalized_objective, execution_mode, state, task_id,
                         predicates_json, progress_json, budget_json, actions_executed, replan_attempts,
                         recovery_attempts, current_action_json, current_observation_json, evidence_json,
                         error, stop_reason, resumable, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            gid, original_request, normalized_objective, execution_mode, state, None,
                            json.dumps(clean_preds), json.dumps(clean_prog), json.dumps(clean_budget),
                            0, 0, 0, "null", "null", "[]", "", "", 0, now, now,
                        ),
                    )
            finally:
                conn.close()
        return self.get_goal(gid) or {"id": gid}

    def update_goal(self, goal_id: str, **kwargs: Any) -> None:
        if not kwargs:
            return
        json_map = {
            "predicates": "predicates_json",
            "progress": "progress_json",
            "budget": "budget_json",
            "current_action": "current_action_json",
            "current_observation": "current_observation_json",
            "evidence": "evidence_json",
        }
        fields: list[str] = []
        vals: list[Any] = []
        for k, v in kwargs.items():
            if k in json_map:
                fields.append(f"{json_map[k]} = ?")
                vals.append(json.dumps(self._strip_sensitive(v)))
            elif k == "resumable":
                fields.append("resumable = ?")
                vals.append(1 if v else 0)
            else:
                fields.append(f"{k} = ?")
                vals.append(v)
        fields.append("updated_at = ?")
        vals.append(time.time())
        vals.append(goal_id)
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(f"UPDATE goals SET {', '.join(fields)} WHERE id = ?", tuple(vals))
            finally:
                conn.close()

    def get_goal(self, goal_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            row = conn.execute("SELECT * FROM goals WHERE id = ?", (goal_id,)).fetchone()
            conn.close()
        return self._hydrate_goal(row) if row else None

    def list_goals(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute("SELECT * FROM goals ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            conn.close()
        return [self._hydrate_goal(r) for r in rows]

    def save_goal_checkpoint(
        self,
        goal_id: str,
        state: str,
        task_id: Optional[str],
        actions_executed: int,
        replan_attempts: int,
        recovery_attempts: int,
        predicates: list[dict[str, Any]],
        progress: list[dict[str, Any]],
        reason: str = "",
    ) -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = time.time()
        clean_preds = self._strip_sensitive(predicates)
        clean_prog = self._strip_sensitive(progress)
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute(
                        """INSERT INTO goal_checkpoints
                        (id, goal_id, state, task_id, actions_executed, replan_attempts, recovery_attempts,
                         predicates_json, progress_json, reason, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            cid, goal_id, state, task_id, int(actions_executed), int(replan_attempts),
                            int(recovery_attempts), json.dumps(clean_preds), json.dumps(clean_prog), reason, now,
                        ),
                    )
            finally:
                conn.close()
        return {
            "id": cid,
            "goal_id": goal_id,
            "state": state,
            "task_id": task_id,
            "actions_executed": int(actions_executed),
            "replan_attempts": int(replan_attempts),
            "recovery_attempts": int(recovery_attempts),
            "predicates": clean_preds,
            "progress": clean_prog,
            "reason": reason,
            "created_at": now,
        }

    def get_goal_checkpoints(self, goal_id: str) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT * FROM goal_checkpoints WHERE goal_id = ? ORDER BY created_at DESC LIMIT 50",
                (goal_id,),
            ).fetchall()
            conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["predicates"] = json.loads(d.pop("predicates_json") or "[]")
            d["progress"] = json.loads(d.pop("progress_json") or "[]")
            out.append(d)
        return out

    def mark_interrupted_goals(self) -> list[dict[str, Any]]:
        """On startup, mark unfinished active goals as 'interrupted' without auto-executing them."""
        now = time.time()
        interrupted: list[dict[str, Any]] = []
        active_states = ("analyzing", "planning", "executing", "verifying", "recovering", "replanning", "waiting_for_approval")
        placeholders = ",".join("?" for _ in active_states)
        with self._lock:
            conn = self._conn()
            try:
                with conn:
                    rows = conn.execute(
                        f"SELECT id, normalized_objective, state FROM goals WHERE state IN ({placeholders})",
                        active_states,
                    ).fetchall()
                    for r in rows:
                        conn.execute(
                            """UPDATE goals
                            SET state = 'interrupted', resumable = 1,
                                stop_reason = 'interrupted_on_restart',
                                error = 'Interrupted by application restart; explicit user resume required.',
                                updated_at = ?
                            WHERE id = ?""",
                            (now, r["id"]),
                        )
                        interrupted.append({"id": r["id"], "objective": r["normalized_objective"], "previous_state": r["state"]})
            finally:
                conn.close()
        if interrupted:
            self.log_audit(
                "startup_interrupted_goals",
                f"Marked {len(interrupted)} unfinished goal(s) as interrupted on startup.",
                {"goal_ids": [g["id"] for g in interrupted]},
            )
        return interrupted
