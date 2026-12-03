"""
The phrasing model: Qwen2.5-7B-Instruct (Apache-2.0) served by llama-server, called through its OpenAI-compatible API.
It only phrases what code fixed (chirii/s7/sampler.py), writes Hinglish questions, and answers them; code verifies
everything it writes. Temperature above 0 for varied wording.
"""

import json
import urllib.request
from typing import Dict, List, Optional

from chirii.s7.sampler import LANG_NOTE, Sample


class Writer:

    def __init__(self, base_url: str, model: str, temperature: float = 0.8, timeout: float = 300):
        self.base_url, self.model, self.temperature, self.timeout = base_url.rstrip("/"), model, temperature, timeout

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 120, temperature: Optional[float] = None) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": self.temperature if temperature is None else temperature}
        request = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)["choices"][0]["message"]["content"].strip()

    def sentence(self, s: Sample) -> str:
        quoted = ", ".join(f'"{p}"' for p in s.phrases)
        avoid = f" Do not use the words: {', '.join(repr(w) for w in s.must_not)}." if s.must_not else ""
        user = (f"Write it in {LANG_NOTE[s.lang]}. The message says: {s.brief}. "
                + (f"Use these exact words somewhere in it: {quoted}. " if s.phrases else "")
                + "Do not add any other date, day, time or amount. The person speaks about themself as I / me / my "
                  f"(or mujhe / mera in Hinglish). One sentence, under 30 words.{avoid}")
        text = self.chat([{"role": "system", "content": "You write one realistic message that a person in India types "
                                                        "into their personal memory assistant app. Reply with the message "
                                                        "only: no quotes, no explanation."},
                          {"role": "user", "content": user}])
        return text.strip().strip('"').strip("“”").splitlines()[0].strip() if text else ""
