"""[INDEPENDENT] Run the EvoSyn Retail closed loop with an external SFT trainer."""
import argparse
from functools import partial
import os
from pathlib import Path
import subprocess

import yaml

from pioneer.paths import HOLDOUT_DIR, KNOWLEDGE_DIR, REPO_ROOT, TAU2_DATA_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True, help="verified task records reserved for feedback")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--trainer", nargs=argparse.REMAINDER, required=True,
                        help="trainer command, last argument; receives --dataset and --out")
    args = parser.parse_args()
    if args.rounds < 1 or not args.trainer:
        parser.error("positive --rounds and a --trainer command are required")
    os.environ.setdefault("TAU2_DATA_DIR", str(TAU2_DATA_DIR))
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    from pioneer.evosyn.loop import diagnose, read_json, read_jsonl, run_loop, synthesize, write_json
    from pioneer.evosyn.state import SynthesisState
    from pioneer.llm import LiteLLMClient
    from pioneer.manifest import write_manifest

    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_path = REPO_ROOT / settings["base_config"]
    config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    params = dict(config["llm"], seed=config["seed"], cache_dir=REPO_ROOT / config["llm"]["cache_dir"],
                  api_base=os.environ["LITELLM_API_BASE"], api_key=os.environ["LITELLM_API_KEY"])
    llm = LiteLLMClient(**params)
    state = SynthesisState.model_validate(settings["state"])
    for allocation in state.allocations:
        state.validate_target(allocation.target)
    diagnostic = [row for row in read_jsonl(args.diagnostic) if row["passed"]]
    if not diagnostic:
        parser.error("--diagnostic needs verified candidate records")
    diagnostic_users = {
        check["details"]["grounding"]["user_id"]
        for row in diagnostic for check in row["report"]["checks"] if check["name"] == "E4"
    }
    holdout = set(read_json(HOLDOUT_DIR / "users.json")) | diagnostic_users

    out = args.out.resolve()
    out.mkdir(parents=True)
    write_manifest(out, base_path)
    holdout_path = out / "excluded_users.json"
    write_json(holdout_path, sorted(holdout))
    knowledge = read_json(KNOWLEDGE_DIR / "retail_world_model.json")

    def train(dataset, folder):
        subprocess.run([*args.trainer, "--dataset", str(dataset), "--out", str(folder)], check=True)
        learner = read_json(folder / "learner.json")
        return LiteLLMClient(**(params | dict(model=learner["model"], api_base=learner["api_base"],
                                              api_key=os.environ["EVOSYN_LEARNER_API_KEY"],
                                              cache_dir=folder / "learner_cache")))

    run_loop(state, out, args.rounds, llm=llm, train=train,
             diagnose_round=lambda learner: diagnose(learner, llm, diagnostic, config["seed"]),
             synthesize_round=partial(synthesize, llm=llm, params=params, config=config, knowledge=knowledge,
                                      pool=[], planner_turns=settings["planner_turns"], holdout_path=holdout_path))


if __name__ == "__main__":
    main()
