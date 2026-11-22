"""[INDEPENDENT] Run Retail synthesis rounds and close the loop through a task-agent trainer."""
import json

from tau2.data_model.tasks import Task

from pioneer.env import RetailSynthEnv
from pioneer.explorer import ExplorerAgent
from pioneer.initializer.contract import scenario_key
from pioneer.initializer.diversity import EntityLedger
from pioneer.llm.native_bridge import native_generation
from pioneer.paths import HOLDOUT_DIR
from pioneer.pipeline import run_rounds
from .agents import design, plan, reflect
from .experience import executed_calls, feedback_for, reference_observation, verified_experience


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def synthesize(state, number, folder, *, llm, params, config, knowledge, pool, planner_turns, holdout_path):
    """Generate one planned batch and return its replay-verified training episodes."""
    metadata = RetailSynthEnv().get_metadata()
    tool_types = {tool["name"]: tool["type"] for tool in metadata["tools"]}
    env = RetailSynthEnv()
    env.init()
    directions = design(llm, state)
    write_json(folder / "plan.json", [d.model_dump(mode="json") for d in directions])
    experiences, candidates = [], []
    index = 0
    for direction in directions:
        for _ in range(direction.budget):
            index += 1
            cid = f"evosyn:{folder.parent.name}:r{number}:s{index}"
            print(cid, direction.target, flush=True)
            shard = folder / f"s{index}"
            shard.mkdir()

            def archive(name, value):
                write_json(shard / f"{name}.json", value)

            def append(row):
                with (shard / "candidates.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            blueprint, history = plan(llm, ExplorerAgent(llm, holdout_path), knowledge, state,
                                      direction.target, cid, planner_turns)
            context = dict(blueprint.model_dump(mode="json", exclude={"scenario"}), target=direction.target,
                           factors={k: state.factors[k].description for k in direction.target})
            archive("blueprint", dict(blueprint=blueprint.model_dump(mode="json"), target=direction.target,
                                      messages=history))
            scenario = blueprint.scenario
            ledger = EntityLedger.from_rows(pool, env, config["evolution"]["max_tasks_per_user"])
            row, _, diagnosis = run_rounds(
                scenario, cid, knowledge=knowledge, params=params, verifier_cfg=config["verifier"],
                seed_instances={r["meta"]["instance_signature"] for r in pool}, append=append,
                ledger_factory=lambda: ledger, rounds=config["rework"]["rounds_per_batch"],
                atomic_action=scenario_key(scenario), archive=archive, blueprint=context, holdout_path=holdout_path)
            if row is None:
                candidates.append(dict(id=cid, verified=False, diagnosis=diagnosis))
                continue
            episode, trials = verified_experience(row, state, direction.target, env, tool_types, metadata)
            candidates.append(dict(id=cid, verified=True, exported=episode is not None, trials=trials))
            if episode is not None:
                pool.append(row)
                experiences.append(episode)
    write_json(folder / "summary.json", candidates)
    return experiences


def diagnose(learner, simulator, diagnostic_rows, seed):
    """Run the ordinary learner on supplied diagnostic tasks using native τ² rewards."""
    env = RetailSynthEnv()
    tool_types = {tool["name"]: tool["type"] for tool in env.get_metadata()["tools"]}
    episodes = []
    with native_generation(learner, user_client=simulator):
        for row in diagnostic_rows:
            task = Task.model_validate(row["task"])
            run = env.run(task, dict(agent="llm_agent", llm_agent=learner.params["model"], seed=seed),
                          dict(llm_user=simulator.params["model"]))
            reward = env.reward(task, run)
            episodes.append(dict(id=task.id, reward=reward.reward, reference=reference_observation(row, tool_types),
                                 executed_tools=[call.name for call in executed_calls(run)],
                                 reward_info=reward.model_dump(mode="json"), trace=run.model_dump(mode="json")))
    return episodes


def run_loop(state, out, rounds, *, synthesize_round, train, diagnose_round, revise=reflect, llm):
    """Carry verified experience and feedback between synthesis rounds."""
    experiences = []
    for number in range(1, rounds + 1):
        folder = out / f"round{number}"
        folder.mkdir(parents=True)
        write_json(folder / "state.json", state.model_dump(mode="json"))
        batch = synthesize_round(state, number, folder)
        write_jsonl(folder / "experience.jsonl", batch)
        if not batch:
            raise RuntimeError(f"round {number} produced no verified training trajectories")
        experiences.extend(batch)
        dataset = folder / "sft.jsonl"
        write_jsonl(dataset, [dict(messages=row["messages"], tools=row["tools"]) for row in experiences])
        learner = train(dataset, folder)
        episodes = diagnose_round(learner)
        feedback = feedback_for(state, episodes, batch)
        write_json(folder / "feedback.json", feedback)
        if number < rounds:
            state, revision = revise(llm, state, feedback)
            write_json(folder / "revision.json", revision.model_dump(mode="json"))
    return state
