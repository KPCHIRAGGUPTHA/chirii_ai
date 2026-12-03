"""
S6c: what each runner records about the memories behind an answer, so that a failure can be labelled retrieval (the
right memory was not given) or model (it was given and not used). F1's F-17 could not be labelled without this.
"""

from typing import Any, Dict, List

from chirii.app.memory.store import MemoryStore


def given_memories(store: MemoryStore, answer: Any) -> Dict[str, Any]:
    """The saved memories given to the model or used by code (id and what the person said), and the memory lines the
    model saw, when the answer went through the model."""
    given: List[Dict[str, Any]] = []
    for item_id in getattr(answer, "given", []) or []:
        item = store.get(item_id)
        if item is not None:
            given.append({"id": item_id, "said": item["text"], "kind": item["kind"]})
    return {"given": given, "memory_lines": list(getattr(answer, "facts", []) or [])}
