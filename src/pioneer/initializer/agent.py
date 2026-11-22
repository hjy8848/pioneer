"""[BLOG] Initializer constructs references through environment tools, not templates."""
import json
import re
from tau2.data_model.tasks import Task
from pioneer.env import RetailSynthEnv
from pioneer.schemas import TaskMeta
from pioneer.explorer import ExplorerAgent
from pioneer.explorer.agent import function
from pioneer.verifier import EvidenceEngine, task_signatures
from .contract import check_actions, scenario_key
from .diversity import candidate_pool
from .requirements import WAIT_FOR_COMPLETION, require_completion_wait

TOOLS = [
    function("query_data", "Inspect real non-holdout entities. where is [[field,op,value],...].",
             {"collection": {"type": "string"}, "where": {"type": "array"}, "limit": {"type": "integer"}}, ["collection"]),
    function("sandbox_execute", "Try a native tool against a fresh environment; cannot modify disk.",
             {"tool": {"type": "string"}, "arguments": {"type": "object"}}, ["tool", "arguments"]),
    function("submit_candidate", "Submit native tau2 Task and TaskMeta. Deterministic preflight returns failures; E8 remains mandatory and runs later.",
             {"task": {"type": "object"}, "meta": {"type": "object", "properties": {
                 "argument_bindings": {"type": "object", "description": "Keys are zero-based action index + '.' + argument name, e.g. 0.record_id.",
                     "additionalProperties": {"type": "object", "properties": {
                         "source": {"type": "string", "enum": ["text", "read"]}}, "required": ["source"]}}},
                 "required": ["argument_bindings"]}}, ["task", "meta"]),
]

# [BLOG] "The recipe never needs to know what your domain is." This prompt holds
# only the role, the task/evidence formats and domain-independent requirements.
# Business constraints come from the payload (policy, tool schemas, verified
# world-model rules); identifier handling comes from the schema-derived
# payload.opaque_id_paths. {domain} is substituted at run time.
SYSTEM = """You are the task Initializer agent [BLOG]. Ground the requested atomic intent
in real non-holdout entities through query_data and sandbox_execute. Construct your own
reference actions, natural user instructions, and machine-checkable READ provenance.
Do not use historical tasks or fixed reference templates. Business constraints come only from
the supplied policy, tool schemas and verified world-model rules: follow them, assume no others.
Task: {id,user_scenario:{instructions:{domain:'{domain}',reason_for_call,known_info,
unknown_info,task_instructions}},evaluation_criteria:{actions:[{action_id,name,arguments}],
communicate_info:[],reward_basis:['DB'] or ['DB','COMMUNICATE']}}.
Meta requires scenario_id,depth=0,expected_outcome (complete/inform/transfer),
structure_signature='',instance_signature='',num_write_actions,read_steps,
argument_bindings,communicate_bindings. The caller fixes scenario_id/depth/outcome.
Every argument needs a binding keyed 'action_index.argument_name'. Expressions:
{source:'text',value:literal} must occur literally in user instructions (authentication
values in known_info); {source:'read',step:0,path:''} references actual prior READ output.
A free-text argument (a message or summary the reference action carries) is bound with a text
expression whose value is a sentence copied verbatim from the user's own words, so write the
argument as that sentence.
read_steps=[{tool:READ_name,arguments:{param:expression}}]. A READ that returns a plain
string is referenced with path=''; other READs return JSON objects.
To select values from a READ output use {source:'read',step:N,path:'<dotted path>',
where:[[<field>,<op>,<operand>]],field:'<field to return>',many:true|false}. many:false
requires exactly one match. Selector operands must appear literally in the user text; use
the exact enum spelling if necessary. Never use list indices to choose from multiple
candidates: give enough user-facing attributes to make every selector unique.
Opaque identifiers: payload.opaque_id_paths lists nested collections (derived from the
database schema) whose keys are machine identifiers a user would not state. Never write
those values in any user instruction field; the Verifier rejects tasks that do. Select such
entities by user-facing attributes and bind them through READ provenance. Identifiers of
top-level collections may appear in user text.
READs are not reference actions. Depth 0 WRITE tasks contain exactly the requested tool
once. Inform tasks use actions=[]; each communicate_info string must have a READ binding.
Formats: reason_for_call, known_info, unknown_info and task_instructions are single strings,
never objects. communicate_bindings is a list (not an object) with exactly one read expression
per communicate_info entry, and each entry must equal, ignoring letter case, the text of the
single value its expression resolves to: one fact per entry such as 'false' or '138.73', never
a sentence or a 'Label: value' pair. The native evaluator looks for each entry in the agent's
reply after lower-casing it and deleting its commas, so an entry must not contain a comma.
Make one entry the value that identifies the entity asked about, so that different tasks do
not repeat identical grounded outcomes. Transfer-outcome tasks contain
exactly the requested transfer tool call; requested_capability must be a capability absent
from the tool list whose underscore-separated words occur in the user text as ordinary words.
Reference arguments must be satisfiable for the chosen entities under the supplied policy
and rules; check them with sandbox_execute before submitting. No initial_state patches in
these depth-zero tasks.
Diversity: payload.candidate_pool lists eligible entities that are not yet used (seeded
sample); choose from it unless you can show no pool entity fits. payload.reuse_limits names
users and (action, entity) pairs that preflight rejects.
Include the exact required completion-wait sentence in task_instructions. The user
must confirm the operation but NOT end at confirmation; wait for actual completion.
Inspect environment, trial the reference, submit. Repair reported preflight failures.

Protocol-only JSON example (invented identifiers/tool; replace with real environment
tools and values, never reuse this example as a task):
{"task":{"id":"example","user_scenario":{"instructions":{"domain":"{domain}",
"reason_for_call":"Update record R123.","known_info":"My email is alex@example.com. Record R123.",
"unknown_info":"","task_instructions":"Set record R123 to active. Wait until the agent confirms completion of your request before ending the conversation."}},
"evaluation_criteria":{"actions":[{"action_id":"a0","name":"update_record",
"arguments":{"record_id":"R123","status":"active"}}],"communicate_info":[],"reward_basis":["DB"]}},
"meta":{"scenario_id":"example","depth":0,"expected_outcome":"complete",
"structure_signature":"","instance_signature":"","num_write_actions":1,
"read_steps":[],"argument_bindings":{"0.record_id":{"source":"text","value":"R123"},
"0.status":{"source":"text","value":"active"}},"communicate_bindings":[]}}
The key is "0.record_id", NOT "action_0.record_id": the first action index is 0.
task.evaluation_criteria.actions[].arguments contains concrete tool values only.
Expressions such as {"source":"read","step":0,"path":"record_id"} belong only in
meta.argument_bindings (or read_steps arguments); never put them in actual action arguments.
"""


# [INDEPENDENT] Appended only for depth > 0, so depth-0 prompts (and their cached
# responses) are unchanged. Domain-agnostic: formats and obligations only.
PARENT_CONTEXT = """
Deeper scenarios (payload.scenario.depth > 0). payload.parent is the verified task this
scenario makes harder; payload.scenario.stressors says how, the last entry being the new one.
Keep the parent's user and entities unless the stressor needs others, and keep every
requirement the parent already meets (READ provenance, refusal or ambiguity evidence).
"""
REFERENCE_CONTRACT = """
Reference actions follow scenario.expected_outcome: complete = every intent, in order;
refuse = no actions at all; partial = only the part the rules permit; when scenario.conditions
is set, only the branch the data selects. The depth-zero rule 'exactly the requested tool once'
does not apply. Extra meta fields, all checked against the real data by the Verifier:
refusal_requests=[{tool,arguments,after_actions?}]: each request the user insists on that the
rules forbid. The Verifier runs it in a sandbox (after the first after_actions reference
actions, when given); the tool must reject it or it must violate a rule.
ambiguity={collection,initial_where,clarified_where}: where-clauses [[field,op,value]]. The
user's first description must match several records and, with the clarification the user
gives only when asked (put it in unknown_info), exactly one.
condition={collection,where,holds,if_true,if_false}: the user's 'if X then A else B'. where is
X as clauses over the collection, holds says whether X is true in the initial data, if_true
and if_false are the two branch tool names; the reference actions contain the branch the data
selects and not the other one.
Comparison goals: a read expression may carry pick={min:field} or pick={max:field}, with
where=[] when there is no filter, to select the single record with the extreme numeric
value. Ties are rejected, so choose entities where the extreme is unique.
"""
DEEPER = PARENT_CONTEXT.rstrip("\n") + REFERENCE_CONTRACT


def build_system(metadata, depth=0, blueprint=None):
    text = SYSTEM.replace("{domain}", metadata["domain"])
    if blueprint is not None:
        return (text + "\n[INDEPENDENT] Ground payload.blueprint and its targeted interaction factors. "
                "Use the scenario contract below." + REFERENCE_CONTRACT)
    return text + DEEPER if depth else text


def normalize_binding_keys(bindings):
    """Normalize the mechanical action_N prefix without inventing source evidence."""
    normalized = {}
    for key, expression in bindings.items():
        canonical = re.sub(r"^action_(\d+)\.", r"\1.", key)
        if canonical in normalized and normalized[canonical] != expression:
            raise ValueError(f"Conflicting meta.argument_bindings entries for '{canonical}'")
        normalized[canonical] = expression
    return normalized


class InitializerAgent:
    def __init__(self, llm, knowledge, holdout_path):
        self.llm, self.knowledge = llm, knowledge
        self.toolbox = ExplorerAgent(llm, holdout_path)
        self.trace, self.messages = [], []
        self.queried = False
        self.last_proposal = None
        # [INDEPENDENT] Every submit_candidate attempt and why it failed, so the
        # "first-pass" statistics are not inflated by in-run self-repair.
        self.submissions = []

    def _pool(self, scenario, candidate_id, ledger, pool_size, seed):
        env = RetailSynthEnv()
        env.init()
        target = scenario.intents[0].atomic_action
        collection, pool, eligible = candidate_pool(env, self.knowledge, target, holdout=self.toolbox.holdout,
            ledger=ledger, seed=f"{seed}:{candidate_id}", size=pool_size)
        return dict(collection=collection, eligible_count=eligible, entities=pool), self._limits(ledger, target)

    def _limits(self, ledger, key):
        return dict(max_tasks_per_user=ledger.max_tasks_per_user,
                    users_at_limit=sorted(u for u, n in ledger.users.items() if n >= ledger.max_tasks_per_user),
                    used_entities_for_this_action=sorted(e for a, e in ledger.pairs if a == key))

    def run(self, scenario, candidate_id, *, previous=None, diagnosis=None, seen_instance=(), max_turns=20,
            ledger=None, pool_size=20, seed=0, parent=None, blueprint=None):
        summary = [{k:r[k] for k in ("rule_id", "tools", "text", "check")} for r in self.knowledge["rules"]]
        metadata = self.toolbox.metadata
        payload = dict(scenario=scenario.model_dump(mode="json"), candidate_id=candidate_id,
            domain=metadata["domain"], tools=metadata["tools"], policy=metadata["policy"], rules=summary,
            opaque_id_paths=metadata["opaque_id_paths"],
            required_sentence=WAIT_FOR_COMPLETION, previous=previous, diagnosis=diagnosis)
        key = scenario_key(scenario)
        if parent is not None:  # key added only when present: depth-0 payloads stay identical
            payload["parent"] = parent
        if blueprint is not None:
            payload["blueprint"] = blueprint
        if ledger is not None:
            if scenario.depth == 0:
                payload["candidate_pool"], payload["reuse_limits"] = self._pool(scenario, candidate_id, ledger, pool_size, seed)
            else:  # deeper tasks extend their parent's entities, so there is no fresh-entity pool
                payload["reuse_limits"] = self._limits(ledger, key)
        messages = [dict(role="system", content=build_system(metadata, scenario.depth, blueprint)),
                    dict(role="user", content=json.dumps(payload))]
        self.trace, self.submissions, self.queried = [], [], False
        self.messages = messages  # the full conversation, kept for the run archive
        for turn in range(max_turns):
            print(f"Initializer {candidate_id} turn={turn + 1}", flush=True)
            message = self.llm.chat(messages, TOOLS, role="initializer")
            messages.append(message)
            for call in message.get("tool_calls", []):
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"])
                    if name == "query_data":
                        response = self.toolbox.dispatch(name, args)
                        self.queried = True
                    elif name == "sandbox_execute":
                        response = self.toolbox.observe(**args)
                    elif name == "submit_candidate":
                        self.last_proposal = args
                        if not self.queried:
                            raise ValueError("query the environment before submitting")
                        task = Task.model_validate(args["task"])
                        meta = TaskMeta.model_validate(args["meta"])
                        meta.argument_bindings = normalize_binding_keys(meta.argument_bindings)
                        task.id, meta.scenario_id = candidate_id, scenario.scenario_id
                        meta.depth, meta.expected_outcome = scenario.depth, scenario.expected_outcome
                        meta.stressors, meta.parent_id = scenario.stressors, scenario.parent_id
                        meta.condition = meta.condition or scenario.conditions
                        meta.ambiguity = meta.ambiguity or scenario.ambiguity
                        require_completion_wait(task)
                        if task.initial_state is not None:
                            raise ValueError("depth-zero initialization uses the seeded database without patches"
                                             if scenario.depth == 0 else "initialization uses the seeded database without patches")
                        check_actions(scenario, [a.name for a in task.evaluation_criteria.actions or []])
                        meta.num_write_actions = sum(a.name != "transfer_to_human_agents" for a in task.evaluation_criteria.actions)
                        report = EvidenceEngine(self.knowledge, holdout=self.toolbox.holdout,
                            seen_instance=seen_instance).evaluate(task, meta, run_e8=False)
                        failed = [c for c in report.checks if not c.passed and c.name != "E8"]
                        if failed:
                            self.submissions.append(dict(turn=turn, stage="preflight", passed=False,
                                failed_checks=[c.name for c in failed], failure_codes=[c.value for c in report.failure_codes]))
                            response = dict(preflight_passed=False, admission_passed=False,
                                failures=[c.model_dump(mode="json") for c in failed])
                        else:
                            reason = None
                            if ledger is not None:
                                env = RetailSynthEnv()
                                env.init(task)
                                reason = ledger.violation(key, *ledger.entities_of(task, meta, env))
                            if reason:
                                self.submissions.append(dict(turn=turn, stage="diversity", passed=False,
                                    failed_checks=["DIVERSITY"], failure_codes=["DIVERSITY"]))
                                response = dict(preflight_passed=False, admission_passed=False, diversity=reason)
                            else:
                                meta.structure_signature, meta.instance_signature = task_signatures(task, meta)
                                self.submissions.append(dict(turn=turn, stage="accepted", passed=True,
                                    failed_checks=[], failure_codes=[]))
                                self.trace.append(dict(turn=turn, name=name, accepted=True))
                                return task, meta
                    else:
                        raise ValueError("unknown Initializer tool")
                except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                    response = dict(error=f"{type(exc).__name__}: {exc}")
                    if name == "submit_candidate":
                        self.submissions.append(dict(turn=turn, stage="contract", passed=False,
                            failed_checks=["CONTRACT"], failure_codes=["CONTRACT"], error=response["error"][:300]))
                self.trace.append(dict(turn=turn, name=name, arguments=call["function"]["arguments"], response=response))
                messages.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(response, default=str)))
            if not message.get("tool_calls"):
                messages.append(dict(role="user", content="Use environment tools and submit_candidate."))
        raise RuntimeError("Initializer budget exhausted; retain this scenario in rework_queue")
