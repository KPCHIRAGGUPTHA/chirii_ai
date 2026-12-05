"""
Hinglish reader sentences from code templates, replacing every Hinglish sentence the 7B wrote (owner, 5 Dec: the
owner's checks found garbled 7B Hinglish twice, r3381 and r214). Each 7B Hinglish row keeps its code-fixed item: the
same values, the same day said, the same earlier sentence for a change (that one is English and stays). Only the
sentence is rewritten, from at least 20 phrasings per type, in everyday Hinglish (ko / tak / baje / har / roz /
dena hai / lena hai / aayega). The same verifier (chirii/s7/verify.py) checks every sentence; a change sentence names
the earlier item by construction (the link).

Values are said in forms the app's own parsers read without doubt: a clock time always has its part of the day
("subah 9 baje") or am/pm; a date range repeats the month ("3 March se 7 March tak").
"""

import random
import re
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Tuple

from chirii.s7.sampler import MONTHS, SUPPLIERS, Sample, amount_phrase, date_phrase
from chirii.s7.verify import problems, subject

cap = lambda s: s[:1].upper() + s[1:]
DAILY = ["roz", "har din", "rozana", "har roz", "daily"]

# ---------------------------------------------------------------- values in Hinglish


def hi_time(rng: random.Random, hhmm: str) -> str:
    h, m = int(hhmm[:2]), hhmm[3:]
    h12 = h % 12 or 12
    part = "subah" if h < 12 else "dopahar" if h < 16 else "shaam" if h < 20 else "raat"
    ampm = "am" if h < 12 else "pm"
    clock = f"{h12}" if m == "00" else f"{h12}:{m}"
    if hhmm == "12:00" and rng.random() < 0.3:
        return "12 noon"
    if rng.random() < 0.65:
        return f"{part} {clock} baje"
    return f"{clock} {ampm}" if rng.random() < 0.8 or m == "00" else f"{h12}.{m} {ampm}"


def hi_date(rng: random.Random, d: date, said_on: date) -> str:
    if d == said_on + timedelta(days=1) and rng.random() < 0.4:
        return "kal"
    p = date_phrase(rng, d, said_on)
    return "kal" if p == "tomorrow" else p


def ko(dp: str) -> str:
    return dp if dp == "kal" else dp + " ko"


def span(rng: random.Random, a: date, b: date) -> str:
    short = rng.random() < 0.3
    month = lambda d: MONTHS[d.month - 1][:3] if short else MONTHS[d.month - 1]
    return f"{a.day} {month(a)} se {b.day} {month(b)} tak"


def plural(*parts: str) -> str:
    return " aur ".join(parts) if len(parts) <= 2 else ", ".join(parts[:-1]) + " aur " + parts[-1]


# ---------------------------------------------------------------- subjects in Hinglish

ROUTINE_HI = {"morning walk": "walk", "evening classes": "class", "office cab": "office cab"}
DAILY_ACTS = ["walk pe jaana", "pooja karni", "paudhon ko paani dena", "dog ko khana dena", "yoga karna",
              "doodh lena", "BP check karna"]
TASK_HI = {   # (object, verb) for "must <task> by <date>"
    "submit the project report": ("project report", "submit karna"), "file the GST return": ("GST return", "file karna"),
    "renew the passport": ("passport", "renew karwana"), "book train tickets": ("train tickets", "book karna"),
    "pay the advance for the hall": ("hall ka advance", "dena"),
    "send the documents to the bank": ("bank ko documents", "bhejna"),
    "submit the scholarship form": ("scholarship form", "submit karna"),
    "return the library books": ("library books", "jama karna"), "complete the KYC": ("KYC", "complete karna"),
    "upload the assignment": ("assignment", "upload karna"),
    "get the certificate attested": ("certificate", "attest karwana"),
    "apply for the leave": ("leave ke liye", "apply karna"), "book the gas cylinder": ("gas cylinder", "book karna"),
}
COMER_HI = {"AC repair man": "AC repair wala", "gas delivery man": "gas wala", "cable guy": "cable wala",
            "courier": "courier wala"}
KEEP_READY_HI = {"gas cylinder delivery": "gas cylinder delivery", "milk man's monthly payment": "doodhwale ka payment",
                 "courier cash on delivery": "courier ka COD", "courier cash": "courier ka COD", "grocery delivery": "grocery delivery",
                 "maid's advance": "bai ka advance", "tailor's charges at pickup": "tailor ke charges pickup pe"}
RANGE_HI = {"exams": ("exams", True), "semester exams": ("semester exams", True), "night shift": ("night shift", False),
            "training workshop": ("training workshop", False), "office offsite": ("office offsite", False),
            "sports meet": ("sports meet", False), "school holidays": ("school ki chhuttiyan", True),
            "relatives' visit": ("rishtedaaron ka visit", False),
            "cousin's wedding functions": ("cousin ki shaadi ke functions", True)}
DATED_HI = {"birthday": "{who} ka birthday", "wedding anniversary": "{who} ki wedding anniversary",
            "naming ceremony": "{who} ke bachche ka naamkaran", "semester exam": "semester exam", "unit test": "unit test",
            "train to Chennai": "Chennai ki train", "flight to Delhi": "Delhi ki flight", "bus to Pune": "Pune ki bus",
            "night shift": "night shift"}
NOTE_HI = {
    "the Wi-Fi password is on the back of the router": "Wi-Fi ka password router ke peeche likha hai",
    "Amma prefers the blue saree for the function": "Amma ko function ke liye blue saree pasand hai",
    "the spare key is with the neighbour": "spare chaabi padosi ke paas hai",
    "the plumber's number is saved as 'Plumber Raju'": "plumber ka number 'Plumber Raju' naam se save hai",
    "the warranty card is in the steel cupboard": "warranty card steel ki almari mein hai",
    "Dr. said to drink more water and walk daily": "doctor ne zyada paani peene aur walk karne ko bola hai",
    "the locker number at the bank is with Murali": "bank locker ka number Murali ke paas hai",
    "the car insurance papers are in the glovebox": "car insurance ke papers glovebox mein hain",
}


def bill_ref(what: str) -> str:
    return f"{what} ka bill" if what in SUPPLIERS else what


# ---------------------------------------------------------------- templates (at least 20 per type)

T: Dict[str, List[str]] = {
    "daily_medicine": [
        "{Med} {daily} {times} leni hai.", "{Daily} {times} {med} lena hai.", "{Med} - {daily} {times}.",
        "{Daily} {times} {med} ki goli.", "{Med} ki tablet {daily} {times} khaani hai.", "{Times} {med}, {daily}.",
        "Dawai: {med}, {daily} {times}.", "{Med} {daily} lena hai, {times}.", "{Daily} {med} {times} pe lena hai.",
        "Mummy ko {daily} {times} {med} deni hai.", "{Med} - {times}, {daily} bina bhoole.",
        "{Daily} {times} wali dawai: {med}.", "Doctor ne bola {med} {daily} {times} lena.", "Papa ki {med} {daily} {times}.",
        "{Times} {med} lena hai {daily}.", "{Med}: {daily}, {times}.", "Reminder: {med} {daily} {times}.",
        "{Daily} {times} {med} yaad se lena.", "{Med} ki dose {daily} {times} hai.", "{Daily} {times} {med} khani hai.",
        "Nani ko {med} {daily} {times} dena hai.",
    ],
    "daily_routine": [
        "{Daily} {times} {act} hai.", "{Times} {act} hai, {daily}.", "{Act} hai {daily} {times}.",
        "{Daily} {times} {act}, bhoolna mat.", "Reminder: {daily} {times} {act}.", "{Act} - {daily} {times}.",
        "{Daily} {act} hai {times}.", "{Times} {daily} {act} hai.", "{Act} {daily} {times} pe.",
        "{Daily} {times} yaad se {act}.", "{Act} ka time {daily} {times} hai.", "{Daily} {times} pe {act} hai.",
        "{Times}: {act}, {daily}.", "Note karo, {daily} {times} {act}.", "{Daily} {times} {act} zaroori hai.",
        "{Act} {daily} {times}, pakka.", "{Times} {act} - {daily}.", "Ghar pe {daily} {times} {act} hai.",
        "Yaad dilana: {daily} {times} {act}.", "{Act} {times} pe, {daily}.", "{Daily} {times} {act} rehta hai.",
    ],
    "weekdays": [
        "{What} {days} {time} hai.", "{Days} {time} {what} hai.", "{What} - {days}, {time}.", "{Days} {what} {time} se hai.",
        "{What} hota hai {days} {time}.", "{Days} {time} {what} jaana hai.", "{What} ka time: {days} {time}.",
        "Reminder: {what} {days} {time}.", "{What} {days} hota hai, {time}.", "{Days} {time} pe {what}.",
        "{What} sirf {days} hai, {time}.", "{Days} {what} hai, {time} se.", "Bachche ka {what} {days} {time} hai.",
        "{Days} {time} {what}, yaad rakhna.", "{What}: {days}, {time}.", "Mera {what} {days} {time} hota hai.",
        "{Days} {time} {what} ke liye nikalna hai.", "{What} {days} hai, timing {time}.", "{Time} {what} hai {days}.",
        "Note: {what} {days} {time}.", "{Days} ko {what} hai {time}.",
    ],
    "weekday_range": [
        "{What} {span} {time} hai.", "{Span} {time} {what} hai.", "{What} - {span}, {time}.", "{Span} {what} {time} se.",
        "{What} hota hai {span}, {time}.", "{Span} {time} {what} jaana hai.", "{What} ka time: {span} {time}.",
        "Reminder: {what} {span} {time}.", "{Span} {time} pe {what}.", "{What} {span} hai, timing {time}.",
        "{Span} {what} hai {time}.", "Bachche ka {what} {span} {time} hai.", "{What}: {span}, {time}.",
        "Mera {what} {span} {time} hota hai.", "{Span} {time} {what} ke liye nikalna hai.", "{Time} {what} hai, {span}.",
        "Note: {what} {span} {time}.", "{Span} {time} {what}, yaad rakhna.", "{What} {span} rehta hai, {time}.",
        "{Span} {what} ka time {time} hai.",
    ],
    "monthly": [
        "{When} {what} {amt} dena hai.", "{What} {amt} {when} bharna hai.", "{What} ka {amt} {when} dena hai.",
        "{When} {what} {amt}.", "{amt} {what} {when} jaata hai.", "{What} {amt} hai, {when}.",
        "{When} {what} ke {amt} dene hote hain.", "{What} {when} {amt} pay karna hai.", "{What} - {amt}, {when}.",
        "{When} {amt} {what} ke liye rakhna hai.", "{What} {amt} {when} kat jaata hai.", "Reminder: {what} {amt} {when}.",
        "{When} {what} bharna hai, {amt}.", "{What} ka payment {amt} {when} hota hai.", "{What}: {amt}, {when} dena hai.",
        "{When} {what} ka {amt} jaata hai.", "Har baar {what} {amt} hota hai, {when} dena hai.",
        "{What} {amt} {when} dena padta hai.", "Note: {what} {amt}, {when}.", "{When} {what} ke {amt} bharne hain.",
    ],
    "income": [
        "{When} {what} {amt} {aati}.", "{What} {amt} {when} {milti}.", "{When} {amt} {what} credit hoti hai.",
        "{What} ke {amt} {when} aate hain.", "{What} {amt} hai, {when} {aati}.", "{When} {what} ke {amt} milte hain.",
        "{amt} {what} {when} account mein {aati}.", "{What} {amt}, {when} {aati}.", "{When} {amt} {what} aata hai.",
        "{What} ka {amt} {when} credit hota hai.", "{What}: {amt}, {when} lena hai.", "Mujhe {when} {what} {amt} {milti}.",
        "{When} {what} {amt} aayega.", "{What} {when} {amt} {aati}, note karo.", "{What} ke {amt} {when} account mein aate hain.",
        "Reminder: {what} {amt} {when} {aati}.", "{When} {amt} {what} lena hai.", "{What} {amt} {when} milna hai.",
        "{When} {what} {aati}, {amt}.", "{amt} {what} {when} {milti}.",
    ],
    "range": [
        "{What} {span} {hai}.", "{Span} {what} {hai}.", "{What}: {span}.", "{What} - {span}.", "{Span} {what}, yaad rakhna.",
        "{What} {span} {chalega}.", "Note karo, {what} {span}.", "{Span} {what} {hai}, us time free nahi.",
        "Reminder: {what} {span}.", "{What} ki dates {span}.", "{Span} ghar pe {what} {hai}.", "{What} {span} {rahega}.",
        "Is baar {what} {span} {hai}.", "{Span} {what}, planning usi hisaab se.", "{What} shuru, {span}.",
        "{What} {span} {hai}, bhoolna mat.", "{Span} poora time {what}.", "{What} ka schedule: {span}.",
        "{Span} busy, {what} {hai}.", "Calendar mein daalo: {what} {span}.",
    ],
    "appointment": [
        "{What} {on} {time} hai.", "{On} {time} {what} hai.", "{What} - {date}, {time}.", "{On} {what} hai, {time}.",
        "{What} {on} {time} pe hai.", "Reminder: {what} {on} {time}.", "{On} {time} {what} ke liye jaana hai.",
        "{What} fix hua {on} {time}.", "{On} {time} mera {what} hai.", "{What}: {date}, {time}.",
        "{On} {time} {what}, yaad rakhna.", "{What} {on} hai, timing {time}.", "{Time} {what} hai, {on}.",
        "Note: {what} {on} {time}.", "{On} {what} {time} se hai.", "{What} ki booking {on} {time} ki hai.",
        "{On} {time} pe {what} hai, late mat hona.", "{What} {on} rakha hai, {time}.", "{On} {time} {what} hai na.",
        "Calendar: {what} {on} {time}.", "{What} {on} {time} pakka hua.",
    ],
    "comes": [
        "{Who} {on} {time} {aayega}.", "{On} {time} {who} {aayega}.", "{Who} {on} {aayega}, {time}.",
        "{On} {who} {aayega} {time}.", "{Who} {time} {aayega}, {on}.", "Reminder: {who} {on} {time} {aayega}.",
        "{On} {time} ghar pe {who} {aayega}.", "{Who} ko {on} {time} bulaya hai.", "{Who} {on} {time} ghar {aayega}.",
        "{On} {time} {who} ka visit hai.", "{Who} ka time {on} {time} hai.", "Note: {who} {on} {time}.",
        "{On} {time} koi ghar pe rehna, {who} {aayega}.", "{Who} {on} {time} pe {aayega}.",
        "{Who} ne bola {on} {time} {aayega}.", "{On} {time} {who} ka aana hai.", "{Who}: {date}, {time}.",
        "{On} {time} {who} ko aana hai.", "{Who} ka {on} {time} aana hai.", "Ghar pe {who} {on} {time} {aayega}.",
    ],
    "deadline": [
        "{Obj} {by} tak {verb} hai.", "{By} tak {obj} {verb} hai.", "{Obj} {verb} hai, last date {by}.",
        "Deadline {by}: {obj} {verb}.", "{By} tak hi time hai, {obj} {verb} hai.", "{By} tak {obj} {verb}, bhoolna mat.",
        "Yaad rakhna, {obj} {by} tak {verb} hai.", "{By} tak {obj} {verb} padega.", "{Obj} {verb} - {by} tak.",
        "{By} tak pakka {obj} {verb} hai.", "{Obj} {verb} hai {by} tak, bhoolna mat.", "Mujhe {by} tak {obj} {verb} hai.",
        "{By} tak {obj} {verb} zaroori hai.", "{Obj} {verb}: deadline {by}.", "{By} tak {obj} {verb} hi hai.",
        "{Obj} {verb} hai, {by} tak ka time hai.", "{By} tak {obj} {verb} hai, warna dikkat hogi.",
        "{Obj} {by} tak {verb} hai na, yaad se.", "Note: {obj} {by} tak {verb}.", "Last date {by}: {obj} {verb}.",
    ],
    "bill": [
        "{Ref} {amt} hai, {by} tak bharna hai.", "{By} tak {ref} ke {amt} dene hain.", "{Ref} {amt}, last date {by}.",
        "{Ref} ka {amt} {by} tak pay karna hai.", "{Ref} {amt} {on} due hai.", "{On} {ref} {amt} bharna hai.",
        "{Ref} aaya hai {amt}, {by} tak dena hai.", "{Ref}: {amt}, due {date}.", "Reminder: {ref} {amt} {by} tak.",
        "{Ref} ke {amt} {by} tak jama karne hain.", "{By} tak {ref} bharna hai, {amt}.", "{Ref} {amt} hai, due {date}.",
        "{Amt} {ref} ke, {by} tak.", "{Ref} {amt} {by} tak dena hai, late fee mat lagwana.",
        "{Ref} ka payment {amt}, {by} tak.", "{On} {ref} ki last date hai, {amt}.", "Note: {ref} {amt} {by} tak bharna.",
        "{Ref} {amt} ka hai, {by} tak bharna.", "{By} tak {amt} {ref} ke liye dene hain.",
        "{Ref} {amt}, {by} tak pay karna, bhoolna mat.",
    ],
    "owe_dated": [
        "{Who} ko {amt} {by} tak lautane hain.", "{By} tak {who} ko {amt} dene hain.", "{Who} se {amt} liye the, {by} tak lautane hain.",
        "{Who} ka {amt} udhaar hai, {by} tak dena hai.", "{Amt} {who} ko dene hain, {by} tak.",
        "Mujhe {who} ko {amt} {by} tak dene hain.", "{Who} ke {amt} {by} tak chukane hain.",
        "{By} tak {who} ka {amt} lautana hai.", "Reminder: {who} ko {amt} {by} tak.", "{Who} ko {amt} dena hai, last date {by}.",
        "{Who} se {amt} udhaar liya tha, {by} tak dena hai.", "{By} tak {who} ke {amt} chuka dena.",
    ],
    "owe": [
        "{Who} ko {amt} dene hain.", "{Who} se {amt} udhaar liye the.", "{Who} ka {amt} udhaar hai mujh par.",
        "Mujhe {who} ko {amt} dene hain.", "{Who} ke {amt} lautane hain.", "{Amt} {who} ko dene baaki hain.",
        "{Who} se {amt} liye the, lautane hain.", "Note: {who} ko {amt} dena hai.", "{Who} ke {amt} chukane hain.",
        "Reminder: {who} ka {amt} dena hai.",
    ],
    "keep_ready": [
        "{On} {what} hai, {amt} cash ready rakhna.", "{What} {on}, {amt} ready rakhna hai.", "{On} {what} ke liye {amt} rakhna.",
        "{Amt} cash rakhna {on}, {what} hai.", "{What} {on} hai, {amt} dena hoga.", "{On} {what}: {amt} cash ready.",
        "Reminder: {on} {what}, {amt} rakhna.", "{What} ke {amt} {on} dene hain, cash rakhna.",
        "{On} {amt} ready rakhna, {what} hai.", "{What} {on} aayega, {amt} cash chahiye.", "{On} {what} ke {amt} dene hain.",
        "{Amt} {on} chahiye, {what} ke liye.", "Note: {what} {on}, {amt} cash.", "{What} - {date}, {amt} ready rakho.",
        "{On} {what} hai toh {amt} nikaal ke rakhna.", "{What} ke liye {on} {amt} cash rakhna hai.",
        "{On} {what}, {amt} dena hai, cash rakhna.", "{Amt} ready rakhna {on}, {what} ke liye.",
        "{What}: {date}, {amt} cash.", "{On} {amt} lagenge, {what} hai.",
    ],
    "receivable_owes": [
        "{Who} se {amt} lene hain.", "{Who} ne {amt} udhaar liye hain.", "{Who} ko {amt} udhaar diye the, lene hain.",
        "{Amt} {who} se lena hai.", "{Who} ke paas mere {amt} hain.", "{Who} se {amt} aane baaki hain.",
        "Note: {who} se {amt} lene hain.",
    ],
    "receivable_return": [
        "{Who} {on} {amt} lautayenge.", "{On} {who} {amt} wapas karenge.", "{Who} se {amt} {on} milenge.",
        "{Who} ne bola {on} {amt} wapas denge.", "{On} {who} se {amt} lene hain.", "{Who} {amt} {on} dene wale hain.",
        "Reminder: {who} se {amt} {on} lena hai.",
    ],
    "receivable_refund": [
        "{Src} se {amt} ka refund {by} tak aayega.", "{Src} ka refund {amt}, {by} tak milna hai.",
        "{By} tak {src} se {amt} refund aayega.", "{Amt} refund {src} se {by} tak aana hai.",
        "{Src} wala refund {amt}, {by} tak.", "Reminder: {src} se {amt} refund {by} tak.",
    ],
    "update_moved_date": [
        "{Ref} ab {on} hai.", "{Ref} {on} shift ho gaya.", "{Ref} postpone hoke {on} ho gaya.", "{Ref} {on} kar diya.",
        "Change: {ref} ab {on}.", "{Ref} aage badh gaya, ab {on}.", "{Ref} reschedule hua, ab {on} hai.",
        "{Ref} ki date badal gayi, ab {date}.", "{Ref} ab {on} rakha hai.", "{Ref} {on} pe shift.", "Update: {ref} {on}.",
        "{Ref} {on} ho gaya hai, time wahi.", "{Ref} ka din badla, ab {date}.", "{Ref} ab {on} karenge.",
        "{Ref} ki nayi date {date} hai.", "{Ref} {on} move ho gaya.", "Ab {ref} {on} hai.", "{Ref} {on} hoga ab.",
        "{Ref} ki date {date} kar di.", "{Ref} shift karke {on} kiya.",
    ],
    "update_instead": [
        "{Ref} instead {on} hai.", "{Ref} uski jagah {on} hai.", "{Ref} ab {on} instead.", "Instead {ref} {on} rakho.",
        "{Ref} us din nahi, {on} hai.", "{Ref} {on} hoga instead.", "{Ref} pehle wale din nahi, {on}.",
        "{Ref} ab {on} karna hai instead.", "{Ref} ab {on} hai, instead.", "{Ref} {on} instead rakha hai.",
        "{Ref} us date pe nahi, ab {on}.", "{Ref} {on} hai, pehle wala din cancel.", "{Ref} instead {on} karenge.",
        "Instead, {ref} {on} hai.", "{Ref} ke liye ab {date} fix hai instead.", "{Ref} {on} hai ab, us din nahi.",
        "{Ref} purane din nahi, {on} hai.", "{Ref} instead {date} pe.", "Plan badla: {ref} {on} instead.",
        "{Ref} ab {on}, pehle wala nahi.",
    ],
    "update_moved_time": [
        "{Ref} ab {time} hai.", "{Ref} ka time badal ke {time} ho gaya.", "{Ref} {time} kar diya.", "Change: {ref} ab {time}.",
        "{Ref} ab {time} pe hai, din wahi.", "{Ref} ka naya time {time} hai.", "{Ref} {time} shift ho gaya.",
        "Update: {ref} {time}.", "{Ref} ab {time} se hai.", "{Ref} ka time {time} kar diya.", "{Ref} {time} pe move hua.",
        "Ab {ref} {time} hai.", "{Ref} {time} hoga ab.", "{Ref} ki timing ab {time} hai.", "{Ref}: naya time {time}.",
        "{Ref} {time} pe rakha hai ab.", "{Ref} ka time change, ab {time}.", "{Ref} din wahi, time {time}.",
        "{Ref} ab {time} karenge.", "{Ref} {time} ho gaya hai.",
    ],
    "update_changed_amount": [
        "{Ref} ka amount ab {amt} hai.", "{Ref} {amt} ho gaya hai.", "{Ref} galat tha, sahi amount {amt} hai.",
        "{Ref} ab {amt} ka hai.", "Change: {ref} {amt}.", "{Ref} ka naya amount {amt}.", "{Ref} badal ke {amt} ho gaya.",
        "Update: {ref} ab {amt}.", "{Ref} {amt} hai ab, date wahi.", "{Ref} ka amount {amt} kar diya.",
        "{Ref} sahi mein {amt} hai.", "Ab {ref} {amt} dena hai.", "{Ref} {amt} ka aaya hai ab.",
        "{Ref} revise hoke {amt} ho gaya.", "{Ref}: amount {amt}.", "{Ref} ka bill {amt} hai ab.",
        "{Ref} {amt} hi dena hai.", "{Ref} correct amount {amt}.", "{Ref} ab {amt}, date same.", "{Ref} {amt} ho gaya, baaki same.",
    ],
    "update_paid": [
        "{Ref} pay kar diya.", "{Ref} bhar diya.", "{Ref} poora paid hai.", "{Ref} de diya, ho gaya.", "{Ref} clear kar diya.",
        "{Ref} ka payment ho gaya.", "Aaj {ref} pay kar diya.", "{Ref} paid, done.", "{Ref} poora bhar diya.",
        "{Ref} ka paisa de diya.", "Update: {ref} paid.", "{Ref} chuka diya.", "{Ref} pay ho gaya hai.",
        "{Ref} bhar diya aaj.", "{Ref} ka pura payment kar diya.", "{Ref} settle kar diya.", "{Ref} de diya poora.",
        "{Ref} ab paid hai.", "{Ref} jama kar diya.", "{Ref} ka bill bhar diya.",
    ],
    "update_part_paid": [
        "{Ref} ke {amt} de diye, baaki baad mein.", "{Ref} mein se {amt} pay kar diya.", "{Ref} ka {amt} bhar diya, baaki pending.",
        "{Amt} de diye {ref} ke, baaki baad mein.", "{Ref}: {amt} paid, baaki baad mein.", "{Ref} ke {amt} jama kiye.",
        "Aaj {ref} ke {amt} diye.", "{Ref} ka thoda diya, {amt}.", "{Ref} mein {amt} paid, baaki dena hai.",
        "{Ref} ke {amt} bhar diye.", "Update: {ref} ke {amt} diye.", "{Ref} ka {amt} pay kiya, baaki next time.",
        "{Amt} pay kiye {ref} ke.", "{Ref} ka part payment {amt}.", "{Ref} ke {amt} chuka diye, baaki baaki hai.",
        "{Ref} mein se {amt} de diya.", "{Ref} {amt} bhar diya, poora nahi.", "{Ref} ke liye {amt} diye aaj.",
        "{Ref} ka {amt} clear, baaki pending.", "Abhi {ref} ke {amt} diye.",
    ],
    "update_cancelled": [
        "{Ref} cancel ho gaya.", "{Ref} cancel hai.", "{Ref} nahi hoga.", "{Ref} cancel kar diya.", "{Ref} called off.",
        "Update: {ref} cancel.", "{Ref} ab nahi hai.", "{Ref} radd ho gaya.", "{Ref} cancel, list se hata do.",
        "{Ref} wala plan cancel.", "{Ref} band, cancel ho gaya.", "{Ref} ki zaroorat nahi, cancel.", "{Ref} cancelled hai.",
        "{Ref} cancel karna pada.", "{Ref} ab cancel hai.", "{Ref} nahi ho raha.", "{Ref} hata do, cancel hai.",
        "{Ref} cancel hua.", "{Ref} cancel kar do.", "{Ref} ka plan drop.",
    ],
    "update_done": [
        "{Ref} ho gaya.", "{Ref} done.", "{Ref} khatam.", "{Ref} ka kaam ho gaya.", "{Ref} aaj ho gaya.", "{Ref} done hai.",
        "{Ref} nipta diya.", "Update: {ref} done.", "{Ref} ho chuka hai.", "{Ref} poora hua.", "{Ref} complete ho gaya.",
        "{Ref} se free ho gaye.", "{Ref} ab ho gaya hai.", "{Ref} kar liya.", "{Ref} hogaya.", "{Ref} finish.",
        "{Ref} ka kaam khatam.", "{Ref} pehle hi ho gaya.", "{Ref} ho gaya, tick karo.", "{Ref} sab ho gaya.",
    ],
    "dated": [
        "{Thing} {on} hai.", "{On} {thing} hai.", "{Thing}: {date}.", "{Thing} - {date}.", "{On} {thing}, yaad rakhna.",
        "Reminder: {thing} {on}.", "{Thing} {on} pakka hai.", "Note karo, {thing} {on}.", "{Thing} ki date {date} hai.",
        "{On} {thing} hai, bhoolna mat.", "Calendar mein daalo: {thing} {on}.", "{Thing} {on} pada hai.",
        "{On} hai {thing}.", "{Thing} {on} hai, yaad hai?", "{Thing} {on} fix hai.", "Is baar {thing} {on} hai.",
        "{On} {thing} ke liye free rehna.", "{Thing} {date} ka hai.", "Yaad se: {thing} {on}.", "{On} {thing} hai na.",
    ],
    "note": [
        "{Note}.", "Yaad rakhna: {note}.", "Note: {note}.", "{Note}, yaad rakhna.", "Bhoolna mat, {note}.",
        "Ek baat: {note}.", "{Note}, note kar lo.", "Info: {note}.", "Yaad se, {note}.", "Likh lo, {note}.",
        "{Note} - kaam ki baat.", "Batana tha, {note}.", "Reminder: {note}.", "Dhyaan rakhna, {note}.",
        "{Note}, bas itna.", "Save kar lo: {note}.", "Yeh yaad rakhna ki {note}.", "Zaroori: {note}.",
        "Pata hona chahiye: {note}.", "{Note}, okay?",
    ],
}


# ---------------------------------------------------------------- one rewrite


def _fill(rng: random.Random, key: str, slots: Dict[str, str]) -> Tuple[str, str]:
    template = rng.choice(T[key])
    full = dict(slots)
    for k, v in slots.items():
        full[cap(k)] = cap(v)
    return re.sub(r"\s+", " ", template.format(**full)).strip(), template


def rewrite(rng: random.Random, s: Sample) -> Tuple[str, str, List[str]]:
    """(sentence, template, value phrases) for sample s, said in Hinglish."""
    item, t, said = s.item, s.type_name, s.said_on
    times = [x for x in [item.get("time"), *item.get("extra_times", [])] if x]
    tps = [hi_time(rng, x) for x in times]
    dp = hi_date(rng, date.fromisoformat(item["date"]), said) if item.get("date") else ""
    ap = amount_phrase(rng, item["amount"]) if item.get("amount") is not None else ""
    base = {"date": dp, "on": ko(dp) if dp else "", "amt": ap, "time": tps[0] if tps else "", "times": plural(*tps)}
    _, about = (None, "") if t.startswith("update_") else (subject(s) if t != "note" else (None, ""))
    if t == "repeat_daily":
        daily = rng.choice(DAILY)
        if item["kind"] == "medicine":
            return (*_fill(rng, "daily_medicine", {**base, "med": about, "daily": daily}), tps + [daily])
        return (*_fill(rng, "daily_routine", {**base, "act": rng.choice(DAILY_ACTS), "daily": daily}), tps + [daily])
    if t == "repeat_weekdays":
        names = [d if rng.random() < 0.7 else d[:3] for d in item["weekdays"]]
        days = rng.choice(["har ", "har hafte "]) + plural(*names)
        return (*_fill(rng, "weekdays", {**base, "what": ROUTINE_HI.get(about, about), "days": days}), [tps[0]])
    if t == "repeat_weekday_range":
        wd = item["weekdays"]
        a, b = wd[0], wd[-1]
        options = [f"har {a} se {b}", f"har hafte {a} se {b} tak", f"har hafte {a[:3]}-{b[:3]}", f"har {a[:3]}-{b[:3]}"]
        if len(wd) == 5 and a == "Monday":
            options += ["har weekday", "weekdays mein"]
        return (*_fill(rng, "weekday_range", {**base, "what": ROUTINE_HI.get(about, about), "span": rng.choice(options)}), [tps[0]])
    if t in ("repeat_monthly", "income"):
        from chirii.s7.templates import FEMININE, HI_DAYS, day_suffix
        day = item["day_of_month"]
        when = rng.choice(HI_DAYS + ["har month {d} ko"]).format(d=f"{day}{day_suffix(day)}", n=day)
        fem = about in FEMININE
        key = "monthly" if t == "repeat_monthly" else "income"
        return (*_fill(rng, key, {**base, "what": about, "when": when, "aati": "aati hai" if fem else "aata hai",
                                   "milti": "milti hai" if fem else "milta hai"}), [ap, when])
    if t == "range":
        what, many = RANGE_HI.get(about, (about, False))
        sp = span(rng, date.fromisoformat(item["date"]), date.fromisoformat(item["end_date"]))
        return (*_fill(rng, "range", {**base, "what": what, "span": sp, "hai": "hain" if many else "hai", "chalega": "chalenge" if many else "chalega", "rahega": "rahenge" if many else "rahega"}), [sp])
    if t in ("appointment", "plain_appointment"):
        return (*_fill(rng, "appointment", {**base, "what": about}), [dp, tps[0]])
    if t == "someone_comes":
        who = COMER_HI.get(about, about)
        return (*_fill(rng, "comes", {**base, "who": who, "aayega": "aayegi" if who.endswith("team") else "aayega"}),
                [dp, tps[0]])
    if t == "deadline":
        obj, verb = TASK_HI[about]
        by = dp + (" " + tps[0] if tps else "")
        return (*_fill(rng, "deadline", {**base, "obj": obj, "verb": verb, "by": by}), [dp] + tps[:1])
    if t == "plain_bill":
        return (*_fill(rng, "bill", {**base, "ref": bill_ref(about), "by": dp}), [ap, dp])
    if t == "owe_by_me":
        if item.get("date"):
            return (*_fill(rng, "owe_dated", {**base, "who": about, "by": dp}), [ap, dp])
        return (*_fill(rng, "owe", {**base, "who": about}), [ap])
    if t == "keep_ready":
        return (*_fill(rng, "keep_ready", {**base, "what": KEEP_READY_HI[about]}), [dp, ap])
    if t == "receivable":
        role = subject(s)[0]
        if role == "refund":
            return (*_fill(rng, "receivable_refund", {**base, "src": re.sub(r"^the ", "", about), "by": dp}), [ap, dp])
        key = "receivable_return" if item.get("date") else "receivable_owes"
        return (*_fill(rng, key, {**base, "who": about}), [ap] + ([dp] if dp else []))
    if t.startswith("dated_"):
        label = re.match(r"(?:(\w+)'s )?(.+)", about)
        thing = DATED_HI[label.group(2)].format(who=label.group(1))
        return (*_fill(rng, "dated", {**base, "thing": thing}), [dp])
    if t == "note":
        note = NOTE_HI[s.brief.split(" (no date")[0]]
        return (*_fill(rng, "note", {**base, "note": note}), [])
    if t.startswith("update_"):
        what = subject(s.earlier)[1]
        ref = bill_ref(what)
        return (*_fill(rng, t, {**base, "ref": ref}), [x for x in (dp, ap, tps[0] if tps else "") if x])
    raise ValueError(f"no Hinglish templates for {t}")


def make(s: Sample, seed: int, tries: int = 12) -> Dict[str, Any]:
    """A Hinglish template sentence for s that passes the verifier, trying up to `tries` draws."""
    last: Dict[str, Any] = {}
    for k in range(tries):
        rng = random.Random(seed * 100 + k)
        text, template, phrases = rewrite(rng, s)
        checked = Sample(s.type_name, "hi", s.said_on, s.item, "template: " + template, phrases, s.earlier, s.must_not)
        found = problems(checked, text)
        if s.type_name.startswith("update_") and not linked(s, text):
            found.append("does not name the earlier item")
        last = {"said": text, "template": template, "problems": found, "tries": k + 1, "kept": not found}
        if not found:
            return last
    return last


def linked(s: Sample, text: str) -> bool:
    """The link check for a change: the sentence names the item said earlier."""
    what = subject(s.earlier)[1]
    return any(w.lower() in text.lower() for w in re.findall(r"[A-Za-z]{3,}", what))


def counts() -> Dict[str, int]:
    return {k: len(v) for k, v in T.items()}
