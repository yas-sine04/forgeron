"""Plan de travail (liste de tâches) que l'agent tient à jour pendant les tâches longues."""

from __future__ import annotations

from .base import Tool, ToolContext, ToolError, ToolResult

STATUSES = ("pending", "in_progress", "completed")
ICONS = {"pending": "☐", "in_progress": "▶", "completed": "☑"}


def render_plan(plan: list[dict]) -> str:
    return "\n".join(f"{ICONS.get(s['status'], '☐')} {s['step']}" for s in plan)


class UpdatePlan(Tool):
    name = "update_plan"
    kind = "meta"
    description = (
        "Create or update your step-by-step plan for multi-step tasks. Send the FULL list each time "
        "with each step's status (pending, in_progress, completed). Keep exactly one step in_progress."
    )
    parameters = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "description": "Ordered list of steps.",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "string", "description": "Short description of the step."},
                        "status": {"type": "string", "enum": list(STATUSES)},
                    },
                    "required": ["step", "status"],
                },
            }
        },
        "required": ["steps"],
    }

    def run(self, ctx: ToolContext, steps: list) -> ToolResult:
        plan = []
        for item in steps:
            if isinstance(item, str):
                plan.append({"step": item, "status": "pending"})
                continue
            if not isinstance(item, dict):
                continue
            text = str(item.get("step") or item.get("description") or item.get("title") or "").strip()
            status = str(item.get("status", "pending")).lower().replace(" ", "_").replace("-", "_")
            if status in ("done", "complete", "finished"):
                status = "completed"
            if status in ("doing", "active", "current", "started"):
                status = "in_progress"
            if status not in STATUSES:
                status = "pending"
            if text:
                plan.append({"step": text, "status": status})
        if not plan:
            raise ToolError("Plan vide : fournis une liste d'étapes {step, status}.")
        ctx.plan[:] = plan
        done = sum(1 for s in plan if s["status"] == "completed")
        return ToolResult("Plan mis à jour :\n" + render_plan(plan), summary=f"{done}/{len(plan)} étapes terminées")
