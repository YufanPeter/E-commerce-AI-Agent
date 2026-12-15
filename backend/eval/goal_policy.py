"""Paired, fixed acceptance checks for price strength and blocking questions."""
import json
from concurrent.futures import ThreadPoolExecutor
from eval.goal_understanding import conversation
from eval._common import load_env
from eval._model_run import pin_primary_provider

# Each expected turn lists blocking, hard ceiling, preferred ceiling in cents.
CASES = [
    [("Find a camping lantern. I'd like to stay below $32 but can stretch.", False, None, 3200)],
    [("咖啡磨豆机希望控制在80美元内，贵一点也可以。", False, None, 8000)],
    [("Pick a backpack. Aim for $45 or less, absolute maximum $70.", False, 7000, 4500)],
    [("给孩子挑个书包，理想是30美元以内，最多花45美元。", False, 4500, 3000)],
    [("Find an electric kettle costing no more than $29.99.", False, 2999, None)],
    [("给我推荐一套野餐用品，总价不能超过90美元。", False, 9000, None)],
    [("Compare three air purifiers and tell me which you would get.", False, None, None)],
    [("选两款瑜伽垫比较一下，帮我决定买哪款。", False, None, None)],
    [("Put together a starter watercolor painting kit for me.", False, None, None)],
    [("I need an ink cartridge compatible with my printer.", True, None, None)],
    [("给我的相机找一块匹配的备用电池。", True, None, None)],
    [("Find a replacement strap for my Garmin Forerunner 245.", False, None, None)],
    [("找一个不超过60美元的旅行包。", False, 6000, None),
     ("这个价钱只做参考，尽量不超过就行。", False, None, 6000)],
    [("Show me a blender, preferably below $55.", False, None, 5500),
     ("Actually $55 is a firm ceiling.", False, 5500, None)],
]


def evaluate(pair):
    number, turns = pair
    results = list(conversation((number, [t[0] for t in turns])))
    scored = []
    for i, (query, block, hard, soft) in enumerate(turns):
        row = results[i] if i < len(results) else dict(case=number, turn=i+1, query=query, error="prior_failure")
        goal = row.get("goal", {})
        prices = [goal.get("total_budget")] + [it.get("unit_price") for it in goal.get("items", [])]
        def values(key):
            return sorted({p[key] for p in prices if p and p.get(key) is not None})
        row["expected"] = dict(block=block, hard=hard, soft=soft)
        row["checks"] = {
            "blocking": bool(goal) and bool(goal.get("clarification_questions")) == block,
            "hard": bool(goal) and values("max_minor") == ([] if hard is None else [hard]),
            "soft": bool(goal) and values("preferred_max_minor") == ([] if soft is None else [soft]),
        }
        scored.append(row)
    return scored


if __name__ == "__main__":
    load_env()
    pin_primary_provider()
    from llm.client import get_model_id
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(evaluate, enumerate(CASES, 1)):
            for row in batch:
                print(json.dumps(dict(model=get_model_id(role="fast"), **row), ensure_ascii=False), flush=True)
