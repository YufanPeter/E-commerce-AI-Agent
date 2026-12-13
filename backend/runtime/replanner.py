from catalog_config import PROFILE
from runtime import llm_planner
from runtime.contracts import Step
from runtime.validators import check, validate_plan


def repair(state, query, issue):
    plan = state.plan
    searches = {s.id: s for s in plan.steps if s.op == "search"}
    failure = {"code": issue.code, **issue.facts}
    failure["request"] = query
    failure["retrieval"] = {
        key: state.outputs[key].retrieval for key in searches if key in state.outputs
    }
    previous = state.patches[-1] if state.patches else {}
    prior = previous.get("rollback")
    failed = searches.get(previous.get("search_id"))
    # A speculative price cap can empty a formerly valid branch. The original
    # shared budget still applies. Re-run the old search if we switch branches.
    can_switch = prior and failed and failed.item == failure.get("item")
    if can_switch:
        failure["shared_budget"] = previous["budget"]
        failure["failed_search"] = failed.id
    if issue.code == "over_budget" and "costs" in failure:
        gap = failure["minimum_minor"] - failure["budget_minor"]
        failure["unit_ceilings_minor"] = {
            s.id: (failure["costs"][s.item] - gap) // plan.goal.items[s.item].quantity
            for s in searches.values()
        }
    patch = llm_planner.revise(plan, failure, state.patches, state.remaining())
    target = searches.get(patch.search_id)
    check(target is not None, "invalid_patch")
    changes = {}
    if failure.get("item") is not None and target.item != failure["item"]:
        check(can_switch, "unrelated_patch")
        changes[failed.id] = Step.model_validate({**failed.model_dump(), **prior})
    replacement = target.model_copy(
        update={
            "query": patch.query.strip(),
            "top_k": patch.top_k,
            "retrieval": patch.retrieval or target.retrieval,
        }
    )
    record = patch.model_dump()
    check(
        replacement != target
        and not any(
            all(p.get(k) == v for k, v in record.items()) for p in state.patches
        ),
        "no_progress",
    )
    changes[target.id] = replacement
    updated = plan.model_copy(
        update={"steps": [changes.get(s.id, s) for s in plan.steps]}
    )
    validate_plan(updated, query, PROFILE.currency)
    if "unit_ceilings_minor" in failure:
        record.update(
            rollback=target.model_dump(include={"query", "top_k", "retrieval"}),
            budget=failure,
        )
    state.plan = updated
    state.patches.append(record)
    state.invalidate(*changes)
