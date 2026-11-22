"""[INDEPENDENT] Executable Retail representation of EvoSyn's factors and budgets."""
from collections import Counter
from operator import contains, eq, ge, le
from typing import Any, Literal

from pydantic import BaseModel, Field


Predicate = tuple[
    Literal["tools", "write_tools", "tool_transitions", "read_count", "write_count", "outcome", "refusal_rules"],
    Literal["eq", "contains", "gte", "lte"],
    Any,
]
OPERATORS = {"eq": eq, "contains": contains, "gte": ge, "lte": le}


class Factor(BaseModel):
    description: str
    values: dict[str, list[Predicate]] = Field(min_length=1)

    def matches(self, value, observation):
        return all(OPERATORS[op](observation[key], target) for key, op, target in self.values[value])


class Allocation(BaseModel):
    target: dict[str, str]
    budget: int = Field(gt=0)


class Direction(Allocation):
    allocation: int = Field(ge=0)


class SynthesisState(BaseModel):
    factors: dict[str, Factor]
    allocations: list[Allocation] = Field(min_length=1)

    def validate_target(self, target):
        for name, value in target.items():
            if name not in self.factors or value not in self.factors[name].values:
                raise ValueError(f"unknown synthesis factor value: {name}={value}")

    def validate_plan(self, directions):
        used = Counter()
        for item in directions:
            self.validate_target(item.target)
            allocation = self.allocations[item.allocation]
            if not allocation.target.items() <= item.target.items():
                raise ValueError(f"direction contradicts its allocation: {item.target}")
            used[item.allocation] += item.budget
        if used != Counter({i: item.budget for i, item in enumerate(self.allocations)}):
            raise ValueError("Designer directions must spend the allocation budgets")

    def observed(self, observation):
        return {name: [value for value in factor.values if factor.matches(value, observation)]
                for name, factor in self.factors.items()}

    def matches(self, target, observation):
        return all(self.factors[name].matches(value, observation) for name, value in target.items())
