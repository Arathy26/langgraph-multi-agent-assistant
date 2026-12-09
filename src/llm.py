"""One place that talks to the OpenAI chat API, and counts every call per agent role."""

import json
from collections import Counter

from src import config


def make_client():
    from openai import OpenAI

    return OpenAI(api_key=config.openai_api_key())


class LLM:
    """Thin wrapper: temperature 0, optional JSON mode, and a per-role call counter."""

    def __init__(self, client=None, model: str | None = None):
        self.client = client or make_client()
        self.model = model or config.OPENAI_CHAT_MODEL
        self.calls: Counter = Counter()

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    def ask(self, role: str, system: str, user: str, json_mode: bool = False) -> str:
        self.calls[role] += 1
        options = {}
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **options,
        )
        return (response.choices[0].message.content or "").strip()

    def ask_json(self, role: str, system: str, user: str) -> dict:
        """Ask for a JSON object. Raises ValueError if the reply is not a JSON object."""
        text = self.ask(role, system, user, json_mode=True)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise ValueError(f"{role} did not return valid JSON") from err
        if not isinstance(data, dict):
            raise ValueError(f"{role} did not return a JSON object")
        return data
