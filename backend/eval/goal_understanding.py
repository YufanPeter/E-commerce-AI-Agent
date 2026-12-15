"""Run real read-only shopping intent extraction, with one JSON result per turn."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import monotonic

from eval._common import load_env
from eval._model_run import pin_primary_provider

CASES = [
    ["Compare two headphones and tell me which to buy"],
    ["Compare two headphones without cables and recommend one"],
    ["Compare two headphones under USD 100. Don't pick a winner."],
    ["Compare two headphones and two keyboards"],
    ["每天坐地铁，想买个100美元以内的耳机，不要入耳式，比较三款，根据评论帮我选一个。"],
    ["找一个 iPhone 手机壳", "是 iPhone 14 Pro，不要透明的", "再便宜些，5 美元以内", "取消预算限制，其他要求不变"],
    ["I need two desk lamps at most $25 each and a mouse, no more than $65 in total."],
    ["Recommend a fragrance-free shampoo, preferably under $20."],
    ["Find a power bank with at least 10000 mAh, under $35.", "Actually, show me hiking boots instead."],
    ["宿舍学习用品，总预算150美元，帮我搭配一套。"],
    ["我想看看两款防晒霜，SPF至少50，比较一下就好，不用替我选。"],
    ["我需要一套在家录播客的装备，合计不超过300美元，替我挑。"],
    ["Which of three office chairs would you get? Ideally below USD 120."],
    ["Compare three coffee makers priced below USD 75, no recommendation."],
    ["找个适合我的笔记本电脑的硬壳保护套。"],
    ["Show me three USB drives, at least 128GB, no Kingston, around $15 each."],
]


def conversation(pair):
    from agent.goal_understanding import understand_goal
    from runtime.contracts import Issue

    case, queries = pair
    previous = None
    for turn, query in enumerate(queries, 1):
        row = {"case": case, "turn": turn, "query": query}
        start = monotonic()
        try:
            previous = understand_goal(query, previous, trace=row)
            row["goal"] = previous.model_dump(mode="json", exclude_defaults=True)
        except Issue as exc:
            row["error"] = exc.code
        row["ms"] = round(1000 * (monotonic() - start))
        yield row
        if "error" in row:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", nargs="*", help="Turns of a single conversation")
    args = parser.parse_args()
    load_env()
    pin_primary_provider()
    from llm.client import get_model_id
    model = get_model_id(role="fast")
    cases = [args.turns] if args.turns else CASES
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(lambda pair: list(conversation(pair)), enumerate(cases, 1)):
            for row in rows:
                print(json.dumps(dict(model=model, **row), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
