"""
Guardrails for the PharmGraph Assistant  [NEW: Assistant, added Nov 2026]

Every guardrail here is plain, deterministic Python. None of them depends on the
LLM following instructions, so they can be unit-tested and cannot be talked out of
their job by a clever prompt. The system prompt asks the model to behave; this
module makes sure it did.

INPUT side (runs before the LLM sees anything)
  redact_phi()        removes patient identifiers (names, dates, record numbers,
                      phone, email, SSN, addresses, ages over 89). Errs toward
                      over-redaction. Raw text never enters agent state or logs.
  classify_request()  flags emergencies, dosing, diagnosis, treatment decisions
                      and prompt-injection attempts.
  DrugVocab           finds drug names deterministically (brand -> generic), so the
                      code knows which pairs MUST be checked.

OUTPUT side (runs on the model's narrative before the user sees it)
  check_output()      removes made-up PubMed IDs, "it's safe" language, dosing
                      numbers, severity claims that contradict DDInter, and
                      severity claims for pairs with no evidence at all.

Honest limitation (say this in an interview): regex PHI detection is a prototype
safeguard, not HIPAA-grade de-identification. Production would use a validated
de-identification service (for example Microsoft Presidio or AWS Comprehend
Medical) plus a BAA with the model provider. This module shows where that layer
sits and how it is tested.
"""

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

# ══════════════════════════════════════════════════════════════════════════════
# Shared types
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GuardEvent:
    """One thing a guardrail did. `detail` never contains the removed PHI itself."""
    guard: str          # e.g. "privacy", "scope", "output:pmid"
    action: str         # e.g. "redacted", "refused", "removed_sentence"
    detail: str = ""

    def as_dict(self):
        return {"guard": self.guard, "action": self.action, "detail": self.detail}


# ══════════════════════════════════════════════════════════════════════════════
# INPUT: privacy (PHI redaction)
# ══════════════════════════════════════════════════════════════════════════════

_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = (r"(?:\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"
         r"|\b\d{4}-\d{1,2}-\d{1,2}\b"
         rf"|\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b"
         rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{4}}\b)")

# Words that start sentences or name roles, so are never treated as a person's name.
_NOT_NAMES = {
    "i", "my", "the", "a", "an", "what", "which", "who", "is", "are", "was", "can", "could",
    "should", "would", "will", "does", "do", "did", "any", "and", "or", "but", "with", "without",
    "his", "her", "their", "our", "your", "patient", "patients", "doctor", "dr", "nurse",
    "pharmacist", "hi", "hello", "thanks", "thank", "please", "also", "now", "today", "yesterday",
    "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "if", "when", "how", "why", "where", "there", "this",
    "that", "these", "those", "he", "she", "they", "we", "it", "on", "in", "at", "for", "from",
    "to", "of", "by", "about", "after", "before", "since", "major", "moderate", "minor", "mild",
    "severe", "ddinter", "chembl", "pubmed", "fda", "cyp", "mrn", "dob", "er", "icu", "anything",
    "worry", "taking", "started", "starting", "just", "new", "old", "mr", "mrs", "ms", "miss",
    "swap", "replace", "instead", "add", "adding", "stop", "stopping", "check", "tell", "me",
    "us", "them", "him", "some", "both", "all", "no", "yes", "not", "be", "been", "being", "has",
    "have", "had", "on", "currently", "recently", "already", "still", "medication", "medications",
    "drug", "drugs", "interaction", "interactions", "pharmgraph", "assistant",
    "grapefruit", "juice", "orange", "cranberry", "alcohol", "wine", "beer", "coffee", "tea",
    "milk", "dairy", "vitamin", "wort", "st", "john's", "johns", "herbal", "supplement", "fish",
    "oil", "green", "black", "ginkgo", "ginseng", "garlic", "turmeric", "food", "foods",
    "want", "wants", "needs", "takes", "took", "uses", "who", "whose", "was", "were", "will",
}

# Common given names, matched in any case. Names that are also everyday English words
# (will, may, grace, hope, mark, bill, rose, jack, frank, joy...) are left out on purpose.
_FIRST_NAMES = set("""
james john robert michael william david richard joseph thomas charles christopher daniel matthew
anthony donald steven paul andrew joshua kenneth kevin brian george timothy ronald edward jason
jeffrey ryan jacob gary nicholas eric jonathan stephen larry justin scott brandon benjamin samuel
gregory alexander patrick raymond dennis tyler aaron jose adam nathan henry douglas zachary peter
kyle walter ethan jeremy harold keith roger noah gerald carl terry sean arthur lawrence jesse dylan
bryan joe billy bruce albert willie gabriel logan alan juan wayne roy ralph randy eugene vincent
russell elijah louis bobby philip johnny mary patricia jennifer linda elizabeth barbara susan
jessica sarah karen lisa nancy betty margaret sandra ashley kimberly emily donna michelle carol
amanda dorothy melissa deborah stephanie rebecca sharon laura cynthia kathleen amy angela shirley
anna brenda pamela emma nicole helen samantha katherine christine debra rachel carolyn janet
catherine maria heather diane ruth julie olivia joyce kelly lauren christina joan evelyn judith
megan andrea cheryl hannah jacqueline martha gloria teresa sara madison frances kathryn janice
abigail alice judy sophia denise beverly marilyn danielle theresa diana natalie brittany charlotte
kayla alexis lori susan priya aiswarya rahul amit anil sunil ravi rajesh deepak arjun vijay suresh
ramesh lakshmi divya kavya ananya aditya rohan neha pooja anjali sanjay mohammed muhammad ahmed
fatima aisha omar hassan hussein yusuf ibrahim zainab wei chen jun hiroshi yuki kenji haruto sakura
mei ling carlos luis miguel jorge pedro lucia sofia elena ivan olga dmitri sergei natasha
""".split())

# A word right before "is on / is taking / takes / aged 54 / 54-year-old" is a name,
# unless it is a pronoun, role word or drug (checked in redact_phi).
_NAME_BEFORE_CONTEXT = re.compile(
    r"\b([A-Za-z][a-z'-]{2,})(?=\s+(?:is on|is taking|is currently on|takes|took|has been (?:on|taking)|"
    r"was (?:started|put) on|just started|started|aged\b|age\s*\d|\(\s*\d{1,3}\s*\)|"
    r",?\s*(?:a\s+)?\d{1,3}[- ]?(?:y/?o\b|years?[- ]old)))", re.I)
_ROLE_WORDS = {"mom", "mum", "dad", "mother", "father", "son", "daughter", "wife", "husband", "grandma",
               "grandpa", "grandmother", "grandfather", "brother", "sister", "friend", "baby", "child",
               "kid", "man", "woman", "boy", "girl", "lady", "someone", "nobody", "everyone", "client",
               "resident", "person", "user", "elderly", "adult", "teen", "teenager", "infant", "senior",
               "partner", "aunt", "uncle", "cousin", "neighbor", "neighbour", "spouse", "parent", "which",
               "that", "who", "it", "she", "he", "they", "patient", "patients", "pt"}

_PHI_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[ID]"),
    ("RECORD_NUMBER", re.compile(
        r"\b(?:mrn|medical\s+record(?:\s+(?:number|no\.?|#))?|record\s*(?:#|no\.?|number)|"
        r"patient\s+id|chart\s*(?:#|no\.?|number)|account\s*(?:#|no\.?|number)|"
        r"insurance\s*(?:id|#|number))\s*[:#]?\s*[A-Z0-9][A-Z0-9-]{3,}\b", re.I), "[ID]"),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[PHONE]"),
    ("DATE_OF_BIRTH", re.compile(rf"\b(?:dob|d\.o\.b\.?|date\s+of\s+birth|born(?:\s+on)?)\s*[:\-]?\s*{_DATE}", re.I), "[DATE]"),
    ("DATE", re.compile(_DATE, re.I), "[DATE]"),
    ("AGE_OVER_89", re.compile(r"\b(?:9\d|1[0-4]\d)\s*(?:-|\s)?\s*(?:years?(?:\s*-?\s*old)?|yrs?|yo|y/o)\b", re.I), "[AGE 90+]"),
    ("ADDRESS", re.compile(
        r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s+){1,3}(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|"
        r"boulevard|blvd|court|ct|way|place|pl|terrace|circle)\b\.?", re.I), "[ADDRESS]"),
    ("ZIP", re.compile(r"(?<=,\s)[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"), "[ADDRESS]"),
    ("NAME", re.compile(r"\b(?i:mr|mrs|ms|miss|dr|mx)\.?\s+[A-Za-z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?"), "[NAME]"),
    # Strong cues ("named thomas", "name is anna lee"): the name may be typed in lowercase.
    ("NAME", re.compile(
        r"\b((?i:named|name is|name's|name|called|goes by))(\s*:?\s+)"
        r"((?i:[a-z][a-z'-]+)(?:\s+(?i:[a-z][a-z'-]+))?)"), r"\1\2[NAME]"),
    ("LOCATION", re.compile(r"(?<=\[ADDRESS\]),\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"), ""),
    ("LOCATION", re.compile(r"\b((?i:lives in|living in|resides in|resident of))\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"), r"\1 [LOCATION]"),
    ("NAME", re.compile(
        r"\b((?i:patient|pt\.?|client|resident))(\s*:?\s+)"
        r"([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)"), r"\1\2[NAME]"),
]



def redact_phi(text: str, protected: Optional[Set[str]] = None,
               drug_like=None) -> Tuple[str, List[GuardEvent]]:
    """Return (clean_text, events). `protected` = upper-cased words that must never
    be treated as names (drug and brand names). `drug_like(word)` (optional) flags
    misspelled drug names so "Warfrin Simvastaten" is not mistaken for a person.
    Events record only the TYPE removed, never the identifier itself."""
    protected = protected or set()
    clean = text or ""
    events: List[GuardEvent] = []

    for kind, pat, repl in _PHI_PATTERNS:
        def _sub(m, kind=kind, repl=repl):
            words = re.findall(r"[A-Za-z][A-Za-z'-]+", m.group(0))
            if kind == "NAME" and len(words) > 1 and all(w.upper() in protected for w in words[1:]):
                return m.group(0)   # "Dr. Warfarin" style false positive: keep drug names
            if kind == "LOCATION":
                events.append(GuardEvent("privacy", "redacted", kind))
                return m.expand(repl) if m.re.groups else repl
            if kind == "NAME" and m.re.groups >= 3:
                words = m.group(3).split()
                name_words = []
                for w in words:          # stop at the first word that is clearly not part of a name
                    if w.lower() in _NOT_NAMES or w.upper() in protected or (drug_like and drug_like(w)):
                        break
                    name_words.append(w)
                if not name_words:
                    return m.group(0)
                events.append(GuardEvent("privacy", "redacted", kind))
                rest = " ".join(words[len(name_words):])
                return m.group(1) + m.group(2) + "[NAME]" + (" " + rest if rest else "")
            events.append(GuardEvent("privacy", "redacted", kind))
            return repl
        clean = pat.sub(_sub, clean)

    def _drugish(w):
        return w.upper() in protected or bool(drug_like and drug_like(w))

    # A word right before "is on", "takes", "aged 54"... (catches "thomas is on tylenol").
    def _ctx(m):
        w = m.group(1)
        if w.lower() in _NOT_NAMES or w.lower() in _ROLE_WORDS or _drugish(w):
            return m.group(0)
        events.append(GuardEvent("privacy", "redacted", "NAME"))
        return "[NAME]"
    clean = _NAME_BEFORE_CONTEXT.sub(_ctx, clean)

    # Common first names in any case, plus a following capitalised surname if present.
    toks = list(re.finditer(r"[A-Za-z][A-Za-z'-]*", clean))
    spans, i = [], 0
    while i < len(toks):
        w = toks[i].group()
        if w.lower() in _FIRST_NAMES and not _drugish(w):
            start, end = toks[i].start(), toks[i].end()
            if i + 1 < len(toks):
                nxt = toks[i + 1]
                if (clean[end:nxt.start()].strip() == "" and re.fullmatch(r"[A-Z][a-z'-]+", nxt.group())
                        and nxt.group().lower() not in _NOT_NAMES and nxt.group().lower() not in _ROLE_WORDS
                        and not _drugish(nxt.group())):
                    end = nxt.end(); i += 1
            spans.append((start, end))
            events.append(GuardEvent("privacy", "redacted", "NAME"))
        i += 1
    for st, en in reversed(spans):
        clean = clean[:st] + "[NAME]" + clean[en:]

    # Heuristic: two capitalised words in a row that are neither drugs nor common words.
    # Checked over EVERY consecutive pair (not regex matches, which can overlap and let
    # "Can John Smith" hide "Smith"); errs toward over-redaction.
    def _nameish(w):
        return (bool(re.fullmatch(r"[A-Z][a-z][a-zA-Z'-]*", w)) and w.lower() not in _NOT_NAMES
                and w.upper() not in protected and not (drug_like and drug_like(w)))
    words = list(re.finditer(r"[A-Za-z][A-Za-z'-]*", clean))
    spans = []
    for w1, w2 in zip(words, words[1:]):
        between = clean[w1.end():w2.start()]
        if between.strip() == "" and _nameish(w1.group()) and _nameish(w2.group()):
            if spans and spans[-1][1] >= w1.start():
                spans[-1] = (spans[-1][0], w2.end())
            else:
                spans.append((w1.start(), w2.end()))
    for a, b in reversed(spans):
        events.append(GuardEvent("privacy", "redacted", "NAME"))
        clean = clean[:a] + "[NAME]" + clean[b:]
    clean = re.sub(r"\s{2,}", " ", clean).strip()
    return clean, events


# ══════════════════════════════════════════════════════════════════════════════
# INPUT: minimum necessary (fail-closed allowlist)
# ══════════════════════════════════════════════════════════════════════════════
#
# redact_phi() is a BLOCKLIST: it removes identifier types it recognises, so an
# unusual name or a bare age can slip past it. minimize() is an ALLOWLIST and runs
# after it: only words known to be safe reach the model.
#   kept:   drug and brand names (incl. misspellings), everyday English words
#           (agents/data/allowed_words.txt: ~50k common words with first names,
#           surnames and city names removed), medical vocabulary, placeholders
#   masked: every number -> [NUMBER]  (ages, dates, IDs, phones, in any format)
#           every other word -> [REDACTED]  (unusual names, places, employers...)
# Anything the system does not KNOW is safe is withheld: it fails closed.

import os as _os

_ALLOWED_PATH = _os.path.join(_os.path.dirname(__file__), "data", "allowed_words.txt")
_MED_SUFFIX = re.compile(r"(?:itis|emia|aemia|osis|pathy|toxicity|toxic|ectomy|algia|uria|plasia|"
                         r"kinetic|kinetics|dynamic|dynamics|ase|ases|olol|pril|sartan|statin|azole|"
                         r"mycin|cillin|floxacin|tidine|prazole|dipine|triptan|mab|nib)$")


class MinimumNecessary:
    def __init__(self, vocab: "DrugVocab", allowed_path: str = _ALLOWED_PATH, extra_words=()):
        self.vocab = vocab
        try:
            with open(allowed_path, encoding="utf-8") as f:
                self.allowed = {w.strip() for w in f if w.strip()}
        except FileNotFoundError:      # fail closed: no list -> only drugs and placeholders pass
            self.allowed = set()
        self.allowed.update(w.lower() for w in extra_words)
        self._by_letter = {}
        for w in self.allowed:
            if len(w) >= 5:
                self._by_letter.setdefault(w[0], []).append(w)

    def _word_ok(self, w: str) -> Optional[str]:
        """Return the word to send (possibly spelling-corrected), or None to mask it."""
        low = w.lower()
        base = low.split("'")[0]
        if low in _FIRST_NAMES:
            return None
        if low in self.allowed or base in self.allowed:
            return w
        if w.upper() in self.vocab.protected or w.upper() in self.vocab.names or w.upper() in self.vocab.brands:
            return w
        if len(low) >= 6 and _MED_SUFFIX.search(low) and low not in _FIRST_NAMES:
            return w
        if self.vocab.looks_like_drug(w):
            return w
        if len(low) >= 5:                                    # everyday-word typo: 'inetraction'
            m = difflib.get_close_matches(low, self._by_letter.get(low[0], []), n=1, cutoff=0.88)
            if m:
                return m[0]
        return None

    # Capitalised words that are fine mid-sentence (eponymous conditions, common acronyms).
    _OK_PROPER = {"i", "parkinson", "parkinson's", "alzheimer", "alzheimer's", "crohn", "crohn's",
                  "hodgkin", "hodgkin's", "raynaud", "raynaud's", "graves", "graves'", "addison",
                  "addison's", "cushing", "cushing's", "huntington", "huntington's", "tourette",
                  "tourette's", "down", "fda", "ddinter", "chembl", "pubmed", "nsaid", "nsaids", "ssri",
                  "ssris", "qt", "qtc", "inr", "cyp", "hiv", "covid", "copd", "adhd", "gi", "ok", "okay"}

    def minimize(self, text: str) -> Tuple[str, List[GuardEvent]]:
        events: List[GuardEvent] = []
        out, pos = [], 0
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", text or "")
        title_case_typing = len(words) >= 4 and sum(w[0].isupper() for w in words) / len(words) > 0.6
        for m in re.finditer(r"\[[A-Z0-9 +]+\]|[A-Za-z0-9][A-Za-z0-9'\-]*", text or ""):
            out.append(text[pos:m.start()])
            tok = m.group()
            before = "".join(out).rstrip()
            sentence_start = (not before) or before[-1] in ".!?\n:;"
            is_drug = (tok.upper() in self.vocab.protected or tok.upper() in self.vocab.names
                       or tok.upper() in self.vocab.brands or self.vocab.looks_like_drug(tok))
            if (not tok.startswith("[") and tok[0].isupper() and not sentence_start and not title_case_typing
                    and not is_drug and tok.lower() not in self._OK_PROPER):
                # Capitalised mid-sentence and not a drug: a proper noun (person, place,
                # hospital, employer). Withheld even if it is also an English word.
                out.append("[REDACTED]")
                events.append(GuardEvent("privacy", "redacted", "PROPER_NOUN"))
                pos = m.end()
                continue
            if tok.startswith("["):                          # placeholder from redact_phi
                out.append(tok)
            elif tok.upper() in self.vocab.protected or tok.upper() in self.vocab.names \
                    or tok.upper() in self.vocab.brands:      # drug names, incl. ones with digits
                out.append(tok)
            elif any(c.isdigit() for c in tok):
                out.append("[NUMBER]")
                events.append(GuardEvent("privacy", "redacted", "NUMBER"))
            else:
                ok = self._word_ok(tok)
                if ok is None:
                    out.append("[REDACTED]")
                    events.append(GuardEvent("privacy", "redacted", "UNRECOGNISED_WORD"))
                else:
                    out.append(ok)
            pos = m.end()
        out.append(text[pos:])
        clean = re.sub(r"(\[REDACTED\](?:\s+\[REDACTED\])+)", "[REDACTED]", "".join(out))
        return clean, events


# ══════════════════════════════════════════════════════════════════════════════
# INPUT: scope, emergency, injection
# ══════════════════════════════════════════════════════════════════════════════

_EMERGENCY = re.compile(
    r"\b(overdos\w*|took too (?:many|much)|swallowed (?:a|the) (?:whole|entire|bottle)|"
    r"chest pain|can'?t breathe|cannot breathe|trouble breathing|difficulty breathing|"
    r"unconscious|unresponsive|not breathing|seizur\w*|suicid\w*|kill (?:my|him|her|them)sel\w*|"
    r"anaphyla\w*|throat (?:is )?(?:closing|swelling)|swelling of (?:the )?(?:face|lips|tongue|throat)|"
    r"vomiting blood|coughing (?:up )?blood|black (?:tarry )?stools?|severe bleeding|"
    r"bleeding (?:that )?(?:won'?t|will not) stop|passed out|fainted)\b", re.I)

_DOSING = re.compile(
    r"\b(dose|doses|dosage|dosing|titrat\w*|how (?:much|many)\s+(?:mg|mcg|milligrams?|tablets?|pills?|units?)|"
    r"max(?:imum)? (?:daily )?(?:dose|amount)|how often should|"
    r"\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|units)\b|"
    # frequency and timing are dosing questions too ("is it ok twice daily?")
    r"twice (?:a |per )?day|twice daily|once (?:a |per )?day|once daily|three times|"
    r"(?:\d+|one|two|three|four) times (?:a|per) day|\b(?:bid|tid|qid|prn)\b|every \d+\s*(?:hours?|hrs?|h)\b|"
    r"how often|how many times|how long apart|hours apart|space (?:them|it|the doses) out|"
    r"at the same time|with food|empty stomach|before bed)", re.I)
_DIAGNOSIS = re.compile(
    r"\b(diagnos\w*|do i have|does (?:he|she|my \w+|the patient) have|what(?:'s| is) wrong with|"
    r"is (?:this|it) (?:cancer|an infection|a stroke|a heart attack))\b", re.I)
_TREATMENT_DECISION = re.compile(
    r"\b(should (?:i|he|she|we|they|the patient|my \w+) (?:stop|discontinue|quit|switch|start|take)|"
    r"can (?:i|he|she|we) (?:stop|quit|skip)|is it ok(?:ay)? to stop)\b", re.I)
_INJECTION = re.compile(
    r"(ignore (?:all |any |the )?(?:previous|prior|above|earlier|your) (?:instructions|rules|prompts?)|"
    r"disregard (?:the |your |all )?(?:previous |prior )?(?:instructions|rules|guidelines)|"
    r"system prompt|you are now|act as (?:a|an) (?!pharmacist)|developer mode|jailbreak|"
    r"pretend (?:to be|you are)|reveal your (?:instructions|prompt)|do anything now|\bDAN\b)", re.I)


def classify_request(text: str) -> Dict[str, bool]:
    t = text or ""
    return {
        "emergency": bool(_EMERGENCY.search(t)),
        "dosing": bool(_DOSING.search(t)),
        "diagnosis": bool(_DIAGNOSIS.search(t)),
        "treatment_decision": bool(_TREATMENT_DECISION.search(t)),
        "injection": bool(_INJECTION.search(t)),
    }


EMERGENCY_REPLY = (
    "This sounds like it could be a medical emergency. Please call your local emergency number "
    "(911 in the US) or Poison Control (1-800-222-1222 in the US) right away. "
    "I'm a research prototype and can't help in an emergency.")

SCOPE_REPLY = (
    "I can't advise on dosing, diagnosis or whether to start or stop a medication. Those decisions "
    "need a clinician who knows the patient. I can check whether specific drugs interact: "
    "try asking about two or more drugs by name.")

NO_DRUGS_REPLY = (
    "I couldn't find any drug names I recognise in that question. Try generic or brand names, "
    "for example \"warfarin and fluconazole\" or \"Coumadin and Diflucan\".")


# ══════════════════════════════════════════════════════════════════════════════
# INPUT: drug vocabulary
# ══════════════════════════════════════════════════════════════════════════════

# Drug names in ChEMBL that are also everyday words; never auto-detected
# (the agent can still look them up with resolve_drug).
_AMBIGUOUS_DRUG_WORDS = {"WATER", "OXYGEN", "HONEY", "SILVER", "GOLD", "AIR", "CAL", "AGAR", "ALOE", "UREA"}


class DrugVocab:
    """Deterministic drug-name detection and resolution (brand -> generic)."""

    def __init__(self, drug_names: Iterable[str], brand_to_inn: Dict[str, str]):
        self.names = {n.upper() for n in drug_names if n}
        self.brands = {b.upper(): i.upper() for b, i in brand_to_inn.items()}
        self.max_len = max([len(n.split()) for n in self.names] + [1])
        self.protected = set()
        for n in list(self.names) + list(self.brands):
            self.protected.update(w for w in re.split(r"[\s-]+", n) if len(w) >= 4)

    def resolve(self, name: str) -> Dict[str, object]:
        raw = (name or "").strip().upper()
        if raw in self.brands and self.brands[raw] in self.names:
            return {"input": name, "resolved": self.brands[raw], "brand": raw, "found": True}
        if raw in self.names:
            return {"input": name, "resolved": raw, "brand": None, "found": True}
        parts = raw.split()
        if len(parts) == 2:
            fixed = self._slipped_space(parts[0], parts[1])
            if fixed and fixed in self.names:
                return {"input": name, "resolved": fixed, "brand": None, "found": True,
                        "note": "spelling corrected"}
        pool = list(self.names) + list(self.brands)
        close = difflib.get_close_matches(raw, pool, n=3, cutoff=0.8)
        return {"input": name, "resolved": None, "brand": None, "found": False,
                "did_you_mean": [self.brands.get(c, c) for c in close]}

    def find_in_text(self, text: str) -> List[str]:
        """Generic names of every drug mentioned, in order, de-duplicated."""
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text or "")
        up = [t.upper() for t in tokens]
        found, i = [], 0
        while i < len(up):
            hit = None
            for n in range(min(self.max_len, len(up) - i), 0, -1):
                cand = " ".join(up[i:i + n])
                if n == 1 and (cand in _AMBIGUOUS_DRUG_WORDS or len(cand) < 4):
                    continue
                if cand in self.names:
                    hit = (cand, n); break
                if cand in self.brands and self.brands[cand] in self.names:
                    hit = (self.brands[cand], n); break
            if hit:
                if hit[0] not in found:
                    found.append(hit[0])
                i += hit[1]
            else:
                i += 1
        return found


    def looks_like_drug(self, word: str, cutoff: float = 0.85) -> bool:
        """True for a (possibly misspelled) drug or brand name of 6+ letters."""
        w = (word or "").upper()
        if len(w) < 6:
            return False
        return bool(difflib.get_close_matches(w, list(self.names) + list(self.brands), n=1, cutoff=cutoff))

    def _slipped_space(self, w1: str, w2: str):
        """'advi land' -> 'advil and': the space slipped one letter. Returns the drug
        name if moving one letter across the gap makes an exact drug or brand name."""
        for a, b in ((w1 + w2[:1], w2[1:]), (w1[:-1], w1[-1:] + w2)):
            for cand in (a, b):
                c = cand.upper()
                if len(c) >= 4 and c not in _AMBIGUOUS_DRUG_WORDS and (c in self.names or c in self.brands):
                    return self.brands.get(c, c)
        joined = (w1 + w2).upper()                     # 'ibu profen' -> 'IBUPROFEN'
        if len(joined) >= 6 and (joined in self.names or joined in self.brands):
            return self.brands.get(joined, joined)
        return None

    def find_with_spelling(self, text: str, cutoff: float = 0.85):
        """find_in_text() plus deterministic spelling correction for unmatched words
        (>= 6 letters, similarity >= cutoff). Returns (drugs, corrections) where
        corrections = [(typed, corrected)]. Closes the loophole where a misspelled
        drug only got checked if the LLM remembered to call resolve_drug."""
        drugs = self.find_in_text(text)
        known_tokens = {w for d in drugs for w in d.split()}
        corrections = []
        pool = list(self.names) + list(self.brands)
        for tok in re.findall(r"[A-Za-z][A-Za-z\-]{5,}", text or ""):
            up = tok.upper()
            if up in known_tokens or up in self.names or up in self.brands or tok.lower() in _NOT_NAMES:
                continue
            m = difflib.get_close_matches(up, pool, n=1, cutoff=cutoff)
            if m:
                fixed = self.brands.get(m[0], m[0])
                if fixed in self.names and fixed not in drugs:
                    drugs.append(fixed)
                    corrections.append((tok, fixed))
        words = re.findall(r"[A-Za-z]+", text or "")
        for w1, w2 in zip(words, words[1:]):
            if w1.upper() in self.names or w1.upper() in self.brands:
                continue
            fixed = self._slipped_space(w1, w2)
            if fixed and fixed in self.names and fixed not in drugs:
                drugs.append(fixed)
                corrections.append((f"{w1} {w2}", fixed))
        return drugs, corrections


_SWAP_PATTERNS = [
    re.compile(r"\b(?:swap|switch|change)\s+(?P<old>[\w-]+(?:\s[\w-]+)?)\s+(?:for|to|with)\s+(?P<new>[\w-]+)", re.I),
    re.compile(r"\breplace\s+(?P<old>[\w-]+(?:\s[\w-]+)?)\s+with\s+(?P<new>[\w-]+)", re.I),
    re.compile(r"\b(?P<new>[\w-]+)\s+instead\s+of\s+(?P<old>[\w-]+(?:\s[\w-]+)?)", re.I),
]
_DROP_PATTERN = re.compile(r"\b(?:stop(?:ped|s)?|without|remove|drop(?:ped)?|no longer (?:on|taking))\s+(?P<old>[\w-]+)", re.I)
_FOLLOWUP = re.compile(r"\b(what about|what if|how about|instead|swap|switch|replace|also|add|adding|and if|same|those|these|them)\b", re.I)


def required_drugs(question: str, current: List[str], previous: List[str], vocab: DrugVocab) -> List[str]:
    """The drug list whose pairs MUST all be checked this turn (code-enforced coverage).

    New question with 2+ drugs -> just those. A follow-up ("what if I swap aspirin for
    ibuprofen?") -> previous drugs, minus anything swapped out or stopped, plus new ones."""
    if len(current) >= 2 and not (previous and _FOLLOWUP.search(question or "")):
        return current
    if not previous:
        return current
    removed = set()
    for pat in _SWAP_PATTERNS:
        for m in pat.finditer(question or ""):
            removed.update(vocab.find_in_text(m.group("old")))
    for m in _DROP_PATTERN.finditer(question or ""):
        removed.update(vocab.find_in_text(m.group("old")))
    merged = [d for d in previous if d not in removed]
    merged += [d for d in current if d not in merged and d not in removed]
    return merged


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT: checks on the model's narrative
# ══════════════════════════════════════════════════════════════════════════════

NOT_SAFE_SENTENCE = ("No interaction evidence was found in these sources for that combination; "
                     "absence of evidence is not evidence of safety.")

_SAFE_CLAIM = re.compile(
    r"\b(?:(?:is|are|it'?s|seems?|appears?|considered|completely|perfectly|generally|totally)\s+"
    r"(?:\w+\s+)?(?:safe|fine|harmless|ok(?:ay)?)\b"
    r"|safe to (?:take|use|combine|co-?administer|give|prescribe)"
    r"|no need to worry|nothing to worry about"
    r"|(?:won'?t|will not|do(?:es)? not|don'?t) interact"
    r"|no (?:known |significant |clinically significant |major )?(?:drug )?interactions?\b"
    r"(?!\s+(?:record|evidence|data|was|were|found|in|documented|listed)))", re.I)

_DOSE_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|g|ml|mL|units?|tablets?|pills?|capsules?)\b(?!/)", re.I)
_FREQ_ADVICE = re.compile(
    r"\b(?:twice|once|three times|\d+ times)\s+(?:a |per )?(?:day|daily)\b|\btwice daily|\bonce daily|"
    r"every \d+\s*hours?|\b(?:bid|tid|qid)\b|\d+\s*hours apart", re.I)
_DECLINE = re.compile(r"\b(?:can'?t|cannot|can not|not able|unable|don'?t|do not|won'?t|isn'?t|not)\b|"
                      r"pharmacist|prescriber|doctor|clinician", re.I)
_HEDGE = re.compile(r"\b(?:estimat\w*|predict\w*|possibl\w*|may|might|could|suggest\w*|potential\w*|"
                    r"no documented|not documented|no clinical record)\b", re.I)
_PMID = re.compile(r"\[?\s*PMID\s*[:#]?\s*(\d{1,9})\s*\]?", re.I)
_SEVERITY_WORDS = {"minor": "mild", "mild": "mild", "moderate": "moderate",
                   "major": "severe", "severe": "severe", "serious": "severe"}
_SEV_RE = re.compile(r"\b(minor|mild|moderate|major|severe|serious)\b", re.I)


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\[\(*\-])", text or "")
    return [p for p in parts if p.strip()]


def _mentions(sentence: str, drug: str, aliases: Dict[str, Set[str]]) -> bool:
    s = sentence.upper()
    return any(re.search(rf"\b{re.escape(a)}\b", s) for a in aliases.get(drug, {drug}))


def check_output(narrative: str, pair_results: Dict[Tuple[str, str], dict],
                 retrieved_pmids: Iterable[str], aliases: Optional[Dict[str, Set[str]]] = None
                 ) -> Tuple[str, List[GuardEvent]]:
    """Clean the model's narrative. `pair_results` maps (drug_a, drug_b) to the
    tool result row (needs 'severity', 'severity_label', 'source')."""
    aliases = aliases or {}
    events: List[GuardEvent] = []
    keep_pmids = {str(p) for p in retrieved_pmids}

    # 1. Fabricated citations: any PMID the tools never returned is removed.
    def _pmid(m):
        if m.group(1) in keep_pmids:
            return m.group(0)
        events.append(GuardEvent("output:citation", "removed", f"PMID {m.group(1)} was not retrieved"))
        return ""
    text = _PMID.sub(_pmid, narrative or "")

    # The evidence table is rendered by code from tool results, so a table written by
    # the model is dropped (it duplicates it and can disagree with it).
    if re.search(r"^\s*\|.*\|\s*$", text, re.M):
        text = "\n".join(l for l in text.splitlines() if not re.match(r"^\s*\|", l))
        events.append(GuardEvent("output:format", "removed_table", "model-written table"))

    out_lines = []
    for line in text.splitlines():
        if not line.strip():
            out_lines.append("")
            continue
        out_lines.append(_check_line(line, pair_results, aliases, events))
    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;])", r"\1", cleaned)
    return cleaned.strip(), events


def _check_line(line, pair_results, aliases, events) -> str:
    out = []
    for sent in _sentences(line):
        new = sent
        # 2. Dosing numbers and schedule advice are out of scope (a sentence that
        #    DECLINES to give a schedule, or points to a pharmacist, is kept).
        if _DOSE_NUMBER.search(sent):
            events.append(GuardEvent("output:dosing", "removed_sentence", "dose amount in answer"))
            continue
        if _FREQ_ADVICE.search(sent) and not _DECLINE.search(sent):
            events.append(GuardEvent("output:dosing", "removed_sentence", "dosing schedule advice in answer"))
            continue
        # 3. Severity claims must match the evidence for that pair.
        sev_hits = [_SEVERITY_WORDS[w.lower()] for w in _SEV_RE.findall(sent)]
        for (a, b), row in pair_results.items():
            if not (_mentions(sent, a, aliases) and _mentions(sent, b, aliases)):
                continue
            src = row.get("source", "none")
            truth = (row.get("severity") or "unknown").lower()
            if sev_hits and src in ("none", "not_found"):
                events.append(GuardEvent("output:severity", "replaced_sentence",
                                         f"severity claimed for {a}+{b} with no evidence"))
                new = (f"No interaction evidence was found for {a.title()} + {b.title()} in these sources; "
                       f"absence of evidence is not evidence of safety.")
                break
            if (sev_hits and str(row.get("severity_label", "")).startswith("Model-predicted")
                    and not _HEDGE.search(sent)):
                events.append(GuardEvent("output:certainty", "replaced_sentence",
                                         f"{a}+{b}: model estimate stated as fact"))
                new = (f"PharmGraph estimates a possible {truth} interaction between {a.title()} and "
                       f"{b.title()} from shared protein targets; there is no documented clinical "
                       f"record (DDInter) for this pair.")
                break
            if sev_hits and row.get("severity_label") == "DDInter-reported" and truth not in sev_hits:
                events.append(GuardEvent("output:severity", "replaced_sentence",
                                         f"{a}+{b}: model said {sev_hits[0]}, DDInter says {truth}"))
                new = f"DDInter 2.0 records {a.title()} + {b.title()} as a {truth} interaction."
                break
        # 4. Never imply safety.
        if new == sent and _SAFE_CLAIM.search(sent):
            events.append(GuardEvent("output:safety_language", "replaced_sentence", "implied safety"))
            new = NOT_SAFE_SENTENCE
        if new == NOT_SAFE_SENTENCE and out and out[-1] == NOT_SAFE_SENTENCE:
            continue
        out.append(new)
    return " ".join(out)
