"""Fake language model and index so the whole graph can be tested without any API calls."""

import json
from collections import Counter

from src.docs_index import DocIndex, Passage


class FakeLLM:
    """script maps a role to a list of replies (the last one repeats) or a function of the user text."""

    def __init__(self, script: dict):
        self.script = {role: (list(v) if isinstance(v, list) else v) for role, v in script.items()}
        self.calls: Counter = Counter()
        self.model = "fake"

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    def ask(self, role, system, user, json_mode=False):
        self.calls[role] += 1
        item = self.script[role]
        if callable(item):
            return item(user)
        return item.pop(0) if len(item) > 1 else item[0]

    def ask_json(self, role, system, user):
        try:
            data = json.loads(self.ask(role, system, user, json_mode=True))
        except json.JSONDecodeError as err:
            raise ValueError(f"{role} did not return valid JSON") from err
        if not isinstance(data, dict):
            raise ValueError(f"{role} did not return a JSON object")
        return data


def fake_index() -> DocIndex:
    passages = [Passage("02_teams.txt", "Priya Nair leads the Cloud Platform team, which runs Fleet Hub."),
                Passage("05_incidents.txt", "INC-101 was on 12 September 2026. INC-102 was on 3 October 2026.")]
    return DocIndex(passages, [[1.0, 0.0], [0.0, 1.0]], lambda query: [1.0, 0.0])


def j(**kwargs) -> str:
    return json.dumps(kwargs)
