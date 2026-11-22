"""[INDEPENDENT] Exercise the two-round EvoSyn contract with fixed learner feedback."""
import json
from functools import partial

from helpers.verifier_cases import candidate, reference_episode
from pioneer.env import RetailSynthEnv
from pioneer.evosyn.agents import reflect
from pioneer.evosyn.experience import feedback_for, observe, verified_experience
from pioneer.evosyn.loop import read_json, read_jsonl, run_loop, synthesize, write_json
from pioneer.evosyn.state import SynthesisState
from pioneer.initializer.requirements import WAIT_FOR_COMPLETION
from pioneer.llm import MockLLM
from pioneer.paths import KNOWLEDGE_DIR
from pioneer.verifier import EvidenceEngine


def tool(name, args):
    return dict(role="assistant", tool_calls=[
        dict(id=name, type="function", function=dict(name=name, arguments=json.dumps(args)))])


def test_two_rounds_promote_a_factor_and_export_matching_native_trajectories(tmp_path, monkeypatch):
    from pioneer import pipeline

    cancel = "cancel_pending_order"
    known = dict(description="Number of writes", values={"one": [["write_count", "eq", 1]]})
    promoted = dict(description="Cancellation execution", values={"cancel": [["write_tools", "contains", cancel]]})
    old = dict(target={}, budget=1)
    new = dict(target={"cancellation": "cancel"}, budget=1)
    state = SynthesisState(factors={"write_complexity": known}, allocations=[old])
    blueprint = dict(user_goal="Cancel an order", environment_conditions=["Order is pending"],
                     tool_interactions=[cancel], policy_constraints=["Confirm before cancellation"],
                     scenario=dict(intents=[dict(atomic_action=cancel)], expected_outcome="complete"))
    llm = MockLLM([
        dict(directions=[dict(allocation=0, **old)]), tool("submit_scenario", {"scenario": blueprint}),
        dict(allocations=[new], promotions=[dict(name="cancellation", factor=promoted, evidence=["diagnostic"])]),
        dict(directions=[dict(allocation=0, **new)]), tool("submit_scenario", {"scenario": blueprint}),
    ])
    data = read_json(KNOWLEDGE_DIR / "retail_world_model.json")
    first_task, first_meta, order, _ = candidate()
    second_task, second_meta, _, _ = candidate(exclude_orders=[order["order_id"]])
    clients = []
    for task, meta in [(first_task, first_meta), (second_task, second_meta)]:
        task.user_scenario.instructions.task_instructions = (
            "I want to cancel this order because it is no longer needed. " + WAIT_FOR_COMPLETION
        )
        clients.append(MockLLM([
            tool("query_data", dict(collection="orders", limit=1)),
            tool("submit_candidate", dict(task=task.model_dump(mode="json"), meta=meta.model_dump(mode="json"))),
        ]))
    client_iter = iter(clients)
    monkeypatch.setattr(pipeline, "LiteLLMClient", lambda **_: next(client_iter))
    engine = EvidenceEngine(data, episode_runner=reference_episode)
    monkeypatch.setattr(pipeline, "verify", lambda task, meta, knowledge, **kw: engine.evaluate(task, meta))
    holdout = tmp_path / "excluded.json"
    write_json(holdout, [])
    run = partial(synthesize, llm=llm, params={"seed": 0}, config={
        "evolution": {"max_tasks_per_user": 8}, "rework": {"rounds_per_batch": 1}, "verifier": {"e2e_trials": 2},
    }, knowledge=data, pool=[], planner_turns=1, holdout_path=holdout)
    widths = []

    def train(dataset, folder):
        rows = read_jsonl(dataset)
        assert all(r["messages"][0]["role"] == "system" for r in rows)
        assert all(r["tools"][0]["type"] == "function" for r in rows)
        widths.append(len(rows))
        return folder.name

    def diagnose(learner):
        return [dict(id="diagnostic", reward=float(learner == "round2"),
                     reference=observe([cancel], {cancel: "write"}, "complete"))]

    out = tmp_path / "trial"
    result = run_loop(state, out, 2, synthesize_round=run, train=train, diagnose_round=diagnose, llm=llm)

    assert widths == [1, 2]
    assert result.allocations[0].target == new["target"]
    assert read_json(out / "round2" / "plan.json")[0]["target"] == new["target"]
    assert read_json(out / "round2" / "summary.json")[0]["trials"][0]["matches"]
    assert read_json(out / "round1" / "revision.json")["promotions"][0]["evidence"] == ["diagnostic"]
    request = json.loads(clients[1].requests[0]["messages"][1]["content"])
    assert request["blueprint"]["target"] == new["target"]

    row = read_jsonl(out / "round2" / "s1" / "candidates.jsonl")[0]
    env = RetailSynthEnv()
    metadata = env.get_metadata()
    types = {tool["name"]: tool["type"] for tool in metadata["tools"]}
    mismatch = SynthesisState(factors={"writes": dict(description="Two writes",
        values={"two": [["write_count", "eq", 2]]})}, allocations=[old])
    episode, trials = verified_experience(row, mismatch, {"writes": "two"}, env, types, metadata)
    assert episode is None
    assert all(trial["reward"] == 1 and not trial["matches"] for trial in trials)


def test_feedback_can_reallocate_existing_dimensions_without_promoting_a_factor():
    no_write = dict(target={"writes": "none"}, budget=1)
    single = dict(target={"writes": "one"}, budget=1)
    state = SynthesisState(factors={"writes": dict(description="Number of writes",
        values={"none": [["write_count", "eq", 0]], "one": [["write_count", "eq", 1]]})},
        allocations=[no_write, single])
    reference = observe(["cancel_pending_order"], {"cancel_pending_order": "write"}, "complete")
    feedback = feedback_for(state, [dict(id="failure", reference=reference, reward=0)], [])
    llm = MockLLM([dict(allocations=[dict(single, budget=2)], promotions=[])])

    revised, revision = reflect(llm, state, feedback)

    assert feedback["slices"] == [dict(factor="writes", value="one", attempts=1, successes=0)]
    assert revised.factors == state.factors
    assert revised.allocations[0].budget == 2
    assert not revision.promotions
