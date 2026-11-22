"""[INDEPENDENT] Reimplement EvoSyn's Designer, Planner, and Reflector with the shared LLM client."""
import json

from pydantic import BaseModel, Field, TypeAdapter

from pioneer.evolver.agent import TOOLS
from pioneer.explorer import ExplorerAgent
from pioneer.initializer.contract import infeasible
from pioneer.schemas import Scenario
from .state import Allocation, Direction, Factor, SynthesisState


def messages(instruction, payload):
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


class Design(BaseModel):
    directions: list[Direction]


def design(llm, state):
    result = Design.model_validate(llm.json(messages(
        "You are the EvoSyn Designer. Return {directions: [{allocation, target, budget}]}. "
        "For each zero-based allocation index, refine its target using the available factor "
        "values and split its exact budget across feasible directions. Keep every allocated target value.",
        state.model_dump(mode="json")), role="designer"))
    state.validate_plan(result.directions)
    return result.directions


class Blueprint(BaseModel):
    user_goal: str
    environment_conditions: list[str]
    policy_constraints: list[str]
    tool_interactions: list[str]
    scenario: Scenario


def plan(llm, toolbox: ExplorerAgent, knowledge, state, target, cid, turns):
    payload = dict(target=target, factors={k: state.factors[k].model_dump(mode="json") for k in target},
                   policy=toolbox.metadata["policy"], tools=toolbox.metadata["tools"],
                   atomic_actions=knowledge["atomic_actions"], rules=knowledge["rules"])
    history = messages(
        "You are the EvoSyn Planner. Use query_data and sandbox_execute to ground the requested "
        "factor values in the environment. Produce an interaction blueprint that realizes them in "
        "the user's conversation and executed tool calls. Call submit_scenario with its scenario "
        "argument shaped as {user_goal, environment_conditions, policy_constraints, tool_interactions, "
        "scenario: {intents:[{atomic_action, notes}], expected_outcome, conditions, ambiguity, rationale}}. "
        "Use only known atomic actions. Return conditions or ambiguity only when the user actually "
        "poses them. Partial needs both a compliant write and a forbidden request.",
        payload)
    for _ in range(turns):
        reply = llm.chat(history, TOOLS, role="planner")
        history.append(reply)
        for call in reply.get("tool_calls") or []:
            command = call["function"]
            try:
                args = json.loads(command["arguments"])
                match command["name"]:
                    case "query_data":
                        result = toolbox.dispatch("query_data", args)
                    case "sandbox_execute":
                        result = toolbox.observe(**args)
                    case "submit_scenario":
                        data = args["scenario"]
                        scenario = dict(data["scenario"], scenario_id=cid, depth=1,
                                        parent_id=None, stressors=[])
                        blueprint = Blueprint.model_validate(dict(data, scenario=scenario))
                        intents = {i.atomic_action for i in blueprint.scenario.intents}
                        if not intents or intents - set(knowledge["atomic_actions"]):
                            raise ValueError("blueprint needs intents drawn from the known atomic actions")
                        if error := infeasible(blueprint.scenario):
                            raise ValueError(error)
                        return blueprint, history
            except (ValueError, KeyError, TypeError) as exc:
                result = {"error": str(exc)}
            history.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(result)))
    raise RuntimeError(f"Planner exhausted {turns} turns for {cid}")


class Promotion(BaseModel):
    name: str
    factor: Factor
    evidence: list[str] = Field(min_length=1)


class Revision(BaseModel):
    allocations: list[Allocation]
    promotions: list[Promotion]


def reflect(llm, state, feedback):
    failures = [row for row in feedback["episodes"] if row["reward"] < 1]
    diagnostics = [{k: v for k, v in row.items() if k != "trace"} for row in failures]
    revision = Revision.model_validate(llm.json(messages(
        "You are the EvoSyn Reflector. Given learner failures, success rates and realized synthesis "
        "coverage, return {allocations:[{target,budget}], promotions:[{name,factor,evidence}]}. "
        "Keep the total budget fixed. Reallocate toward documented weaknesses. Promote an evidence-backed "
        "factor only if existing factors do not capture it and the Planner can instantiate it. "
        "Factor format: {description, values: {value_name: [[feature, operator, operand], ...]}}. "
        "Each value is a conjunction of predicates. Evidence is a list of failed diagnostic task IDs "
        "whose reference observations match this factor. Use only supported predicate features/operators. "
        "List no promotions when reallocation suffices.",
        dict(state=state.model_dump(mode="json"), slices=feedback["slices"], coverage=feedback["coverage"],
             failures=diagnostics,
             predicate_schema=TypeAdapter(Factor).json_schema())), role="reflector"))
    factors = dict(state.factors)
    failed_references = {item["id"]: item["reference"] for item in failures}
    for item in revision.promotions:
        if item.name in factors or any(item.factor.values == f.values for f in factors.values()):
            raise ValueError(f"factor already represented: {item.name}")
        for eid in item.evidence:
            if eid not in failed_references or not any(
                item.factor.matches(value, failed_references[eid]) for value in item.factor.values
            ):
                raise ValueError(f"promotion {item.name} lacks matching failed evidence: {eid}")
        factors[item.name] = item.factor
    updated = SynthesisState(factors=factors, allocations=revision.allocations)
    if sum(a.budget for a in updated.allocations) != sum(a.budget for a in state.allocations):
        raise ValueError("Reflector changed the total synthesis budget")
    for allocation in updated.allocations:
        updated.validate_target(allocation.target)
    return updated, revision
