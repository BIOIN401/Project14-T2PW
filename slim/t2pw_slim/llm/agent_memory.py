"""The search loop's memory of its own calls (job 40, ERRORS.md A23).

Over the 32 rows the loop made 354 calls; 105 were the same tool with the same arguments as an earlier call (urea asked for hsa00190 8
times, pterin ran one Rhea query 9 times) and 105 came back empty. A repeat is answered from here, with the earlier answer and a
"repeat" mark, and costs no live call and no call of the budget. ``repeats`` and ``empty`` go to the run's notes.
"""
from __future__ import annotations

import json

ALIAS = {"query": "q"}   # the model writes "q" or "query" for the same argument
EMPTY = ("(no result)", "(no paper)")


def key_of(tool: str, args: dict) -> str:
    """Tool plus the arguments, lower-cased, spaces folded, "why" and empty values left out, so a retyped call is the same call."""
    norm = {ALIAS.get(k, k): " ".join(str(v).casefold().split()) for k, v in args.items() if v not in (None, "") and k != "why"}
    return tool + " " + json.dumps(norm, sort_keys=True, ensure_ascii=False)


def is_empty(text: str, err: str) -> bool:
    return bool(err) or text.strip() in EMPTY or not text.strip()


class Memory:
    def __init__(self) -> None:
        self.calls: dict[str, tuple[int, str]] = {}   # key -> (number of the call, what the model was shown)

    def seen_before(self, key: str) -> bool:
        return key in self.calls

    def remember(self, key: str, number: int, shown: str) -> None:
        self.calls.setdefault(key, (number, shown))

    def again(self, key: str) -> str:
        n, shown = self.calls[key]
        return (f"REPEAT: this is the same tool and the same arguments as your call {n}. No new lookup was made. Do not ask it again: change "
                f"the words, use another tool, or give your steps and finish. The answer then was:\n{shown}")
