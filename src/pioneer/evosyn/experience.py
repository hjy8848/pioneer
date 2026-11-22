"""[INDEPENDENT] Measure realized tool behavior and export replay-verified training episodes."""
from collections import Counter

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import AssistantMessage, ToolMessage
from tau2.data_model.simulation import SimulationRun
from tau2.data_model.tasks import Task
from tau2.utils.llm_utils import to_litellm_messages


def observe(tools, tool_types, outcome, refusal_rules=()):
    return dict(tools=tools, write_tools=[t for t in tools if tool_types[t] == "write"],
                tool_transitions=[f"{a}->{b}" for a, b in zip(tools, tools[1:])],
                read_count=sum(tool_types[t] == "read" for t in tools),
                write_count=sum(tool_types[t] == "write" for t in tools),
                outcome=outcome, refusal_rules=sorted(set(refusal_rules)))


def executed_calls(simulation):
    succeeded = {m.id for m in simulation.messages if isinstance(m, ToolMessage) and not m.error}
    return [call for m in simulation.messages if isinstance(m, AssistantMessage)
            for call in m.tool_calls or [] if call.id in succeeded]


def refusal_rules(row):
    return [rule for check in row["report"]["checks"] if check["name"] == "E5"
            for request in check["details"].get("requests", []) for rule in request["failed_rules"]]


def successful_trials(row):
    e8 = next(c for c in row["report"]["checks"] if c["name"] == "E8")
    for trial in e8["details"]["trials"]:
        if trial["reward"] == 1:
            yield trial, SimulationRun.model_validate(trial["simulation"])


def reference_observation(row, tool_types):
    _, simulation = next(successful_trials(row))
    return observe([c.name for c in executed_calls(simulation)], tool_types,
                   row["meta"]["expected_outcome"], refusal_rules(row))


def verified_experience(row, state, target, env, tool_types, metadata):
    """Use the native strict replay of E8 and check the realized factor values."""
    task = Task.model_validate(row["task"])
    expected_writes = [(a.name, a.arguments) for a in task.evaluation_criteria.actions
                       if tool_types[a.name] == "write"]
    trials = []
    for trial, simulation in successful_trials(row):
        calls = executed_calls(simulation)
        actual_writes = [(c.name, c.arguments) for c in calls if tool_types[c.name] == "write"]
        observation = observe([c.name for c in calls], tool_types, row["meta"]["expected_outcome"], refusal_rules(row))
        reward = env.reward(task, simulation).reward
        matches = state.matches(target, observation)
        trials.append(dict(trial=trial["trial"], reward=reward, observation=observation,
                           matches=matches, writes_match=actual_writes == expected_writes))
        if reward == 1 and matches and actual_writes == expected_writes:
            # Use the ordinary task-agent policy prompt. The E8 teacher can see the reference.
            system = SYSTEM_PROMPT.format(domain_policy=metadata["policy"], agent_instruction=AGENT_INSTRUCTION)
            messages = [dict(role="system", content=system), *to_litellm_messages(simulation.messages)]
            return dict(id=task.id, observation=observation, trial=trial["trial"],
                        messages=messages, tools=[tool["openai_schema"] for tool in metadata["tools"]]), trials
    return None, trials


def feedback_for(state, episodes, experiences):
    counts = Counter((name, value) for row in experiences
                     for name, values in state.observed(row["observation"]).items() for value in values)
    slices = {}
    for episode in episodes:
        for name, values in state.observed(episode["reference"]).items():
            for value in values:
                aggregate = slices.setdefault((name, value), [0, 0])
                aggregate[0] += 1
                aggregate[1] += episode["reward"] == 1
    return dict(episodes=episodes,
                slices=[dict(factor=name, value=value, attempts=total, successes=success)
                        for (name, value), (total, success) in sorted(slices.items())],
                coverage=[dict(factor=name, value=value, count=count)
                          for (name, value), count in sorted(counts.items())])
