"""
The phrasing model: Qwen2.5-7B-Instruct (Apache-2.0) served by llama-server, called through its OpenAI-compatible API.
It only phrases what code fixed (chirii/s7/sampler.py), writes Hinglish questions, and answers them; code verifies
everything it writes. Temperature above 0 for varied wording.
"""

import json
import urllib.request
from typing import Dict, List, Optional

from chirii.s7 import reader
from chirii.s7.sampler import LANG_NOTE, Sample


LANGUAGE_STYLE = {
    "en": "Write it in plain English only, no Hindi words, in the first person (I, me, my).",
    "in": "Write it in casual Indian English as typed on a phone, English words only (no Hindi), first person; a small "
          "typo or a missing word is fine. Example style: 'electrician coming tmrw 11 am, need to be home'.",
    "hi": "Write it in natural Hinglish as urban Indians type it: English nouns with Hindi grammar words in Latin letters "
          "(hai, ko, ka, ki, se, tak, karna hai, dena hai, aana hai). Example style: 'Kal subah 10 baje dentist ke paas "
          "jaana hai', 'Ravi ko ₹500 wapas dene hain by Friday', 'Rent ₹15,000 har mahine 5 tareekh ko'. Do not start "
          "every sentence with 'Mujhe'.",
}


# Short style examples per family, written by the builder (fictional; not from any evaluation set). The writer sees
# three of the right language; they show the shape, not the content.
EXAMPLES = {
    "repeat": {"en": ["Calcium tablet every day at 9 pm after dinner.", "Swimming every Tuesday and Saturday at 6:30 am.",
                      "Society maintenance ₹2,100 on the 7th of every month.", "Office cab every Mon-Fri at 8:15 am."],
               "hi": ["Roz raat 9 baje calcium ki goli leni hai.", "Har Tuesday aur Saturday subah 6:30 am swimming hai.",
                      "Maintenance ₹2,100 har mahine 7 tareekh ko dena hai.", "Office cab every Mon-Fri 8:15 am pe aati hai."]},
    "range": {"en": ["My cousin's wedding functions are from 12 to 15 May.", "Annual exams from 3 March to 9 March."],
              "hi": ["12 se 15 May tak cousin ki shaadi ke functions hain.", "Annual exams 3 March se 9 March tak hain."]},
    "update": {"en": ["The plumber visit is moved to 19 July, same time.", "Water purifier service is now at 4 pm, same day.",
                      "Paid the full school van fee today.", "Paid ₹1,000 of the tailor's bill today, rest later.",
                      "Gas agency revised the bill, now ₹960, same due date.", "Car service on the 22nd is cancelled."],
               "hi": ["Plumber ab 19 July ko aayega, time same.", "Water purifier service ab shaam 4 baje hai, din wahi.",
                      "School van ki poori fee aaj de di.", "Tailor ko aaj ₹1,000 de diye, baaki baad mein.",
                      "Gas ka bill revise ho gaya, ab ₹960, due date wahi.", "22 ko wali car service cancel ho gayi."]},
    "money": {"en": ["I owe Kiran ₹700 for the movie tickets.", "Keep ₹640 cash ready for the gas delivery on 9 June.",
                     "Anil owes me ₹3,500, he'll return it on 30 June.", "Pension of ₹28,000 comes on the 1st of every month."],
              "hi": ["Kiran ko ₹700 dene hain movie tickets ke.", "9 June ko gas delivery hai, ₹640 cash ready rakhna hai.",
                     "Anil ne ₹3,500 udhaar liye hain, 30 June ko wapas karega.", "Har mahine 1 tareekh ko ₹28,000 pension aati hai."]},
    "event": {"en": ["The carpenter comes on 14 August at 11 am.", "Parent-teacher meeting on 3 September at 10 am, I have to be there.",
                     "Have to submit the insurance claim form by 20 August."],
              "hi": ["Carpenter 14 August ko subah 11 baje aayega.", "3 September ko 10 am PTM hai, jaana zaroori hai.",
                     "Insurance claim form 20 August tak submit karna hai."]},
    "plain": {"en": ["Electricity bill ₹1,480 due 18 March.", "Meena's birthday is on 2 April.", "Train to Mysuru on 11 May."],
              "hi": ["Bijli ka bill ₹1,480, 18 March tak bharna hai.", "Meena ka birthday 2 April ko hai.", "11 May ko Mysuru ki train hai."]},
}


def family(type_name: str) -> str:
    if type_name.startswith("repeat"):
        return "repeat"
    if type_name.startswith("update"):
        return "update"
    if type_name in ("range",):
        return "range"
    if type_name in ("owe_by_me", "keep_ready", "receivable", "income"):
        return "money"
    if type_name in ("appointment", "someone_comes", "deadline", "plain_appointment"):
        return "event"
    return "plain"


class Writer:

    def __init__(self, base_url: str, model: str, temperature: float = 0.6, timeout: float = 300):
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
        style = LANGUAGE_STYLE[s.lang]
        shown = EXAMPLES[family(s.type_name)]["hi" if s.lang == "hi" else "en"]
        examples = " ".join(f'"{e}"' for e in shown[:3] if e)
        user = (f"{style} Messages of this kind look like: {examples} (different content). The message says: {s.brief}. "
                + (f"Use these exact words somewhere in it: {quoted}. " if s.phrases else "")
                + "Keep the meaning exactly: who pays whom, what is due, what happens when. Do not add any other date, "
                  f"day, time or amount. One natural sentence, under 25 words.{avoid}")
        text = self.chat([{"role": "system", "content": "You write one realistic message that a person in India types "
                                                        "into their personal memory assistant app. Reply with the message "
                                                        "only: no quotes, no explanation."},
                          {"role": "user", "content": user}])
        return text.strip().strip('"').strip("“”").splitlines()[0].strip() if text else ""

    def read_back(self, text: str, said_on) -> Optional[Dict]:
        """The 7B reads the sentence with the S7 reader prompt at temperature 0 (the read-back check): a sentence is
        kept only if this reading equals the item code fixed, so its meaning is the intended one."""
        # compact: only kind, date, time and amount (pilot 3: the full JSON made each check slow on the CPU)
        full = reader.schema()
        compact = {"type": "object", "properties": {k: full["properties"][k] for k in ("kind", "date", "time", "amount")},
                   "required": ["kind", "date", "time", "amount"]}
        body = {"model": self.model, "messages": reader.messages(text, said_on), "max_tokens": 80, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {"name": "item", "schema": compact}}}
        request = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        try:
            return json.loads(content)
        except ValueError:
            return None
