"""[INDEPENDENT] Route native tau2 participants through our cached LLM boundary.

Temporary, process-local adapters leave upstream source untouched. This scoped
bridge is used by the sequential verifier, not concurrent native simulations.
"""
import json
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def native_generation(client, *, user_client=None):
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.utils.llm_utils import to_litellm_messages

    def for_role(role, participant):
        def generate(model, messages, tools=None, **kwargs):
            if model != participant.params["model"]:
                raise ValueError(f"{role} must use its configured model")
            response = participant.chat(to_litellm_messages(messages),
                                   [t.openai_schema for t in tools] if tools else None,
                                   seed=kwargs.get("seed", participant.params["seed"]), role=role)
            calls = [ToolCall(id=c["id"], name=c["function"]["name"],
                              arguments=json.loads(c["function"]["arguments"]))
                     for c in response.get("tool_calls", [])]
            record = participant.records[-1] if participant.records else {}
            return AssistantMessage(role="assistant", content=response.get("content"),
                tool_calls=calls or None, cost=record.get("cost_usd"), usage=record.get("usage"))
        return generate

    with patch("tau2.agent.llm_agent.generate", for_role("agent", client)), \
            patch("tau2.user.user_simulator.generate", for_role("user_simulator", user_client or client)):
        yield
