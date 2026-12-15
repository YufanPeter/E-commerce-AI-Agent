"""Read-only adapters. No branch writes to another branch's draft."""

from dataclasses import dataclass, field

from agent.execution import draft_session
from runtime import llm_planner
from runtime.bundle import Candidate, combinations, eligible, validate_selection
from runtime.goal_binding import offer_allowed, within
from runtime.quality import validate_fit
from runtime.ranking import graph_facts, rank_offers, review_passages
from runtime.validators import category_ok, check, limit, minor
from search.goal_query import strategy_for
from search.strategy import Strategy


@dataclass
class Output:
    reason: str = ""
    retrieval: dict = field(default_factory=dict)
    cards: dict = field(default_factory=dict)
    parsed: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    options: list = field(default_factory=list)
    table: object = None
    selected: tuple = ()
    citations: dict = field(default_factory=dict)

    def summary(self):
        return {
            **self.retrieval,
            "product_ids": list(self.cards)
            or [r.key for r in self.rows or self.selected],
            "options": len(self.options),
            "evidence_count": len(self.evidence),
        }


class Nodes:
    def __init__(self, state, tools, query, draft):
        self.state = state
        self.goal = state.plan.goal
        self.tools = tools
        self.query = query
        self.draft = draft

    def __call__(self, step, deps):
        # Step.op is a closed Literal validated before any model-selected operation runs.
        return getattr(self, step.op)(step, list(deps.values()))

    def search(self, step, _):
        session = draft_session(self.draft)
        item = self.goal.items[step.item]
        cap = limit(self.goal)
        request = self.goal.structured
        if request:
            strategy = strategy_for(request, step.item, step.retrieval)
        else:
            strategy = Strategy(
                self.goal.objective, item.quantity, tuple(self.goal.preferences),
                (cap // item.quantity) / 100 if cap is not None else None,
                bundle=len(self.goal.items) > 1, required=tuple(item.required),
                excluded=tuple(item.excluded), retrieval=step.retrieval,
            )
        result = self.tools["recommend"].run(
            step.query,
            session,
            slots={"top_k": step.top_k, "runtime_branch": True, "strategy": strategy},
        )
        data = result.payload
        summary = data.get("summary") or {}
        if request and summary.get("unavailable_terms"):
            check(False, "unavailable_category", item=step.item, category=item.category)
        check(
            not data.get("error")
            and not data.get("groups")
            and not any(
                summary.get(k)
                for k in (
                    "needs_clarification",
                    "unavailable_terms",
                    "instead_of",
                    "over_budget",
                    "relaxed",
                )
            ),
            "constraints_unresolved",
        )
        cards = {p["product_id"]: p for p in data.get("products", [])[: step.top_k]}
        check(cards, "no_candidates")
        return Output(
            cards=cards,
            parsed=session.recall_parsed() or {},
            retrieval={
                **(data.get("debug", {}).get("retrieval") or {}),
                "strategy": strategy.objective,
                "query": step.query,
                "top_k": step.top_k,
            },
        )

    def details(self, step, inputs):
        source = inputs[0]
        item = self.goal.items[step.item]
        details = self.tools["compare"].load_details(list(source.cards))
        by_id = {d.product_id: d for d in details}
        rows = []
        matched = 0
        for pid, card in source.cards.items():
            detail = by_id.get(pid)
            if not detail or not category_ok(item.category, detail):
                continue
            matched += 1
            skus = [
                s
                for s in detail.skus
                if eligible(item, detail, s)
                and s.price > 0
                and offer_allowed(self.goal, step.item, detail, s, minor(s.price))
                and (len(self.goal.items) > 1 or not self.goal.structured
                     or not self.goal.structured.total_budget
                     or within(self.goal.structured.total_budget, minor(s.price)))
                and (
                    source.parsed.get("max_price") is None
                    or s.price <= source.parsed["max_price"]
                )
                and (
                    source.parsed.get("min_price") is None
                    or s.price >= source.parsed["min_price"]
                )
            ]
            if skus:
                row = Candidate(
                    step.item,
                    detail,
                    min(skus, key=lambda s: s.price),
                    card,
                    item.quantity,
                )
                if limit(self.goal) is None or row.cost <= limit(self.goal):
                    rows.append(row)
        check(by_id, "missing_details")
        check(matched, "category_mismatch", expected=item.category)
        check(len(rows) >= self.goal.count, "insufficient_results", available=len(rows))
        rows, ranking = rank_offers(self.state, self.query, rows)
        return Output(rows=rows, parsed=source.parsed, retrieval=ranking)

    def evidence(self, step, inputs):
        facts = {}
        for row in inputs[0].rows:
            facts.update(review_passages(row.detail, self.goal.preferences))
        check(facts, "missing_evidence")
        return Output(evidence=facts)

    def bundle(self, step, inputs):
        branches = sorted((x for x in inputs if x.rows), key=lambda x: x.rows[0].item)
        return Output(
            options=combinations(self.goal, [x.rows for x in branches]),
            evidence={k: v for x in inputs for k, v in x.evidence.items()},
        )

    def compare(self, step, inputs):
        branch = next(x for x in inputs if x.rows)
        rows = branch.rows[: self.goal.count]
        session = draft_session(self.draft)
        session.task.constraints = branch.parsed
        selections = {r.key: r.sku.sku_id for r in rows}
        table = self.tools["compare"].compare_details(
            self.query, session, {"selections": selections}, [r.detail for r in rows]
        )
        products = (table.payload.get("comparison") or {}).get("products", [])
        check(
            [p["product_id"] for p in products] == list(selections),
            "comparison_changed",
        )
        for p, row in zip(products, rows):
            check(
                minor(p["price"]) == row.cost
                and (p.get("sku") or {}).get("sku_id") == row.sku.sku_id,
                "invalid_sku",
            )
        return Output(
            rows=rows,
            table=table,
            parsed=branch.parsed,
            options=[(r,) for r in rows],
            evidence={k: v for x in inputs for k, v in x.evidence.items()},
        )

    def select(self, step, inputs):
        source = inputs[0]
        options = source.options
        citations = {}
        reason = ""
        if (
            self.goal.objective == "cheapest"
            or self.goal.objective == "fit"
            and not self.goal.preferences
            and len(self.goal.items) > 1
            and not source.evidence
        ):
            choice = min(options, key=lambda rows: sum(r.cost for r in rows))
        else:
            choices = []
            for rows in options:
                facts = {}
                for r in rows:
                    facts.update(graph_facts(r))
                    facts[r.key + ":title"] = r.detail.title[:240]
                    if r.card.get("rating"):
                        facts[r.key + ":rating"] = str(r.card["rating"])
                    if r.detail.attributes:
                        facts[r.key + ":attributes"] = str(r.detail.attributes)[:240]
                    facts.update(
                        {
                            k: v
                            for k, v in source.evidence.items()
                            if k.startswith(r.key + ":")
                        }
                    )
                choices.append(
                    {"facts": facts, "total_minor": sum(r.cost for r in rows)}
                )
            pick = llm_planner.choose(self.query, choices, self.state.remaining())
            check(
                pick.option is not None and pick.option < len(options),
                "missing_evidence",
            )
            facts = choices[pick.option]["facts"]
            check(
                pick.evidence and all(k in facts for k in pick.evidence),
                "invalid_citation",
            )
            check(
                not source.evidence or any(k in source.evidence for k in pick.evidence),
                "missing_evidence",
            )
            choice = options[pick.option]
            reason = pick.reason.strip()
            citations = {k: facts[k] for k in pick.evidence}
        validate_selection(self.goal, choice)
        quality = validate_fit(self.state, self.query, choice, citations, reason)
        return Output(
            selected=choice,
            citations=citations,
            reason=reason,
            retrieval={
                "quality": quality,
                "graph_citations": [k for k in citations if ":graph:" in k],
            },
        )
