"""Minimal call into the LongRCA attribution method, using this repo's config.json.

Run: ./.venv/bin/python longrca_demo.py [trajectory.json]
     (no argument -> the small inline trajectory below, one real model call)

The method locates the episode that first committed the surviving defect by looking at the
`DiagnostAgent (-> ActionAgent)` handoffs, so a trajectory must contain at least one step named exactly that.
"""
import json
import sys

from longrca_attribution import LongRCAAttributionEngine

TRAJECTORY = {
    "task_id": "demo-001",
    "task_description": "修复导出接口 404：文件名生成与删除逻辑不一致",
    "steps": [
        {"step": "request", "role": "user", "name": "human", "content": "导出用户资料时接口返回 404，请修复。"},
        {"step": "handoff-1", "role": "assistant", "name": "DiagnostAgent (-> ActionAgent)",
         "content": "计划：只改 delete.js 里的删除逻辑，picture.js 的文件名生成不用动。"},
        {"step": "action-1", "role": "assistant", "name": "ActionAgent",
         "content": "已在 delete.js 中补充路径校验，确认 picture.js 无需修改。"},
        {"step": "test-out", "role": "tool", "name": "Computer_terminal",
         "content": "FAILED test_export_profile: TypeError: Cannot convert undefined or null to object"},
    ],
}


def main() -> None:
    engine = LongRCAAttributionEngine(config_path="config.json", cache_dir=".longrca_cache")
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as handle:
            trajectory = json.load(handle)
    else:
        trajectory = TRAJECTORY

    result = engine.locate(trajectory, include_diagnostics=True)
    print("critical_step_id:", result["critical_step_id"], "| confidence:", result["confidence"])
    print("reason:", result["reason"])
    print("usage:", result["usage"])
    print("episodes (handoff steps):", result["diagnostics"]["handoff_steps"])


if __name__ == "__main__":
    main()
