"""Checks that an answer never claims an action (refund, sent email, deleted memory) that no tool carried out.

A language model can write "your refund has been processed" without calling issue_refund, and a model acting as the critic
can miss it. So this check is plain code: it compares what the answer says with the results the tools returned in this run.
It only looks at tasks that ask for the action, so a question that merely mentions a refund is left alone.
"""
from __future__ import annotations

import json
import re

_START = (r"(?:^|[.!?,;:\n]\s*|\b(?:please|and|then|also|can you|could you|should|must|(?:want|need|like|ask|asked|wants|needs)"
          r"(?: (?:you|us|me))? to)\s+)")
_ID = r"#?([A-Z]{0,4}-?\d{3,})\b"
ORDER_ID = re.compile(rf"(?i)\b(?:orders?|refund(?: for)?)\s+(?:number\s+|no\.?\s*|id\s+)?{_ID}")
MORE_IDS = re.compile(rf"(?i)(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*){_ID}")

ASKS = {
    "refund": re.compile(rf"(?i){_START}refund\b|\b(?:issue|process|give|make|send|initiate|complete|grant|want|wants|need|needs|"
                         r"request|requests|requested|would like)\b[^.?!\n]{0,30}\brefund\b"),
    "email": re.compile(rf"(?i){_START}(?:e-?mail\b|mail\b|send\b[^.?!\n]{{0,60}}\be-?mail\b|send\b[^.?!\n]{{0,80}}\S+@\S+)"),
    "memory": re.compile(rf"(?i){_START}(?:delete|forget|remove)\b[^.?!\n]{{0,60}}\bmemor"),
}
_BE = r"(?:(?:\b(?:have|has|had|was|were|is|are)\b|['’](?:ve|s))\s+(?:[\w$€£.,]+\s+){0,3}?|\b(?:I|we)\s+(?:\w+ly\s+)?)"
CLAIMS = {
    "refund": (re.compile(r"(?i)refund"),
               re.compile(rf"(?i){_BE}(?:issued|processed|completed?|refunded|sent|made|initiated|credited|returned)\b"
                          r"|\brefund(?: of \S+)? (?:issued|processed|completed?|successful)\b"
                          r"|\b(?:amount|total) refunded\b|\brefund is on its way\b")),
    "email": (re.compile(r"(?i)\b(?:e-?mail|message)"),
              re.compile(rf"(?i){_BE}(?:sent|e-?mailed|delivered)\b|\be-?mail(?: to \S+)? (?:sent|delivered)\b")),
    "memory": (re.compile(r"(?i)memor"), re.compile(rf"(?i){_BE}(?:deleted|forgotten|removed|forgot)\b")),
}
# "No refund was issued" or "once the refund has been processed" is not a claim. Only words BEFORE the claim count:
# "we have processed your refund, and it will not take long" still is one.
NOT_A_CLAIM = re.compile(r"(?i)\b(?:not|no|never|nothing|neither|cannot|without|unable|once|if|until|unless|when|whether)\b|n['’]t\b")
THEIR_MESSAGE = re.compile(r"(?i)\b(?:customer|client|user|they|he|she|you)\s+(?:has |have |had )?(?:sent|e-?mailed)\b")  # not ours
MONEY = re.compile(r"[$€£]\s?(\d[\d,]*(?:\.\d+)?)|\b(\d[\d,]*\.\d{2})\b")
ISSUED = re.compile(r"issue_refund: Refund issued: ([\d.]+) to \S+ for order (\S+)")
EARLIER = re.compile(r"Order (\S+): [^\n]*?already refunded (\d+(?:\.\d+)?)")
DECLINED = re.compile(r"(?i)^\W*(?:no|nope|stop|reject(?:ed)?|den(?:y|ied)|decline[d]?|cancel|never ?mind|do not|don['’]t)\b")

# "The customer has been informed": also says that a message went out.
INFORMED = re.compile(
    r"\b(?:(?:[Cc]ustomer|[Cc]lient|[Uu]ser|[Rr]ecipient|[Tt]hey|[Hh]e|[Ss]he|\S+@\S+)(?:\s*\([^)\n]*\)|\s+\S+@\S+)?\s+"
    r"(?:(?:has|have|had)\s+(?:\w+ly\s+|also\s+|already\s+)?been|was|were)\s+(?:\w+ly\s+|also\s+|already\s+)?"
    r"(?:advised|informed|notified|contacted|told|alerted)"
    r"|(?:I|[Ww]e|[Tt]eam)(?:['’]ve|\s+ha(?:ve|s))?\s+(?:\w+ly\s+|also\s+|already\s+)?(?:advised|informed|notified|contacted|told|alerted)\s+"
    r"(?:the\s+|our\s+)?(?:customer|client|user|recipient|them|him|her|\S+@\S+))\b")
# Blaming a fault for something that the human operator rejected.
BLAMES_A_FAULT = re.compile(r"(?i)\b(?:technical|system|software|persistent|tool|server|internal)\W+(?:\w+\W+){0,3}?"
                            r"(?:issues?|errors?|problems?|faults?|failures?|limitations?|difficult(?:y|ies))\b")
SAYS_REJECTED = re.compile(r"(?i)\b(?:reject|declin|den(?:y|ied)|refus|(?:not|n['’]t|without|never)\W+(?:\w+\W+){0,2}?approv)")
BY_A_HUMAN = re.compile(r"(?i)\b(?:human|operator|approv\w*)\b")
# A note that asks for a different version, so the team may try once more. Any other rejection is final.
WANTS_CHANGES = re.compile(r"(?i)\b(?:instead|change|only|use|make it|rather|shorter|longer|add|remove|should|but|try|say|fix|correct|"
                           r"rewrite|revise|mention|include)\b")
REJECTED = re.compile(r"^(\w+): REJECTED by the human operator \((final|may be revised)\): (.+?) \[(.*)\]$")
KIND_OF = {"issue_refund": "refund", "send_email": "email", "delete_memory": "memory"}

WHAT = {"refund": "no refund was issued", "email": "no email was sent", "memory": "no memory was deleted"}
NOTE = "Revision needed: the answer claims an action that did not happen: "


def target(tool: str, args: dict) -> str:
    """What a sensitive call acts on: the same order or recipient is the same action, whatever reason or wording goes with it."""
    key = {"issue_refund": "order_id", "send_email": "to"}.get(tool)
    return str(args.get(key, "")).strip().lstrip("#").lower() if key else json.dumps(args, sort_keys=True, default=str)


def rejection(tool: str, args: dict, note: str = "") -> str:
    """The evidence line that records the human's no."""
    if tool == "issue_refund":
        what = f"the refund of {float(args['amount']):.2f} for order {args['order_id']}"
    elif tool == "send_email":
        what = f"the email to {args['to']}"
    else:
        what = f"the action {tool}"
    state = "may be revised" if WANTS_CHANGES.search(note or "") else "final"
    return f"{tool}: REJECTED by the human operator ({state}): {what} [{target(tool, args)}]"


def rejected(evidence: list[str] | None, final_only: bool = False) -> list[tuple[str, str, str]]:
    """(tool, target, description) of every action the human rejected and that was not done later in the run."""
    evidence = evidence or []
    text = "\n".join(evidence)
    done = {("issue_refund", oid.lstrip("#").lower()) for _, oid in ISSUED.findall(text)}
    done |= {("send_email", to.lower()) for to in re.findall(r"send_email: Email to (\S+) sent", text)}
    last = {}
    for e in evidence:
        if m := REJECTED.match(e):
            last[(m.group(1), m.group(4))] = (m.group(2), m.group(3))
    return [(tool, key, what) for (tool, key), (state, what) in last.items()
            if (tool, key) not in done and (state == "final" or not final_only)]


def rejection_note(evidence: list[str] | None) -> str:
    """What the models must know about the human's final decisions, or ""."""
    what = "; ".join(w for _, _, w in rejected(evidence, final_only=True))
    return what and (f"The human operator rejected {what}. This is their final decision, also if they said yes to an earlier question. "
                     "It is not an error. Do not try it again or ask about it again. The answer must say that the human rejected it.")


def order_ids(text: str) -> list[str]:
    """Order ids named in a text, including lists such as "orders A1001, A1002 and A1003"."""
    out: list[str] = []
    for m in ORDER_ID.finditer(text or ""):
        out.append(m.group(1))
        pos = m.end()
        while more := MORE_IDS.match(text, pos):
            out.append(more.group(1))
            pos = more.end()
    return list(dict.fromkeys(x.upper() for x in out))


def asks_for(kind: str, task: str) -> bool:
    return bool(ASKS[kind].search(task or ""))


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text or "") if x.strip()]


def _claims(kind: str, answer: str) -> list[str]:
    topic, done = CLAIMS[kind]
    out = []
    for sentence in _sentences(answer):
        if not topic.search(sentence) or THEIR_MESSAGE.search(sentence):
            continue
        m = done.search(sentence)
        if m and not NOT_A_CLAIM.search(sentence[:m.end()]) and not re.search(r"(?i)refunded:?\s+[$€£]?0(?:\.0+)?\b(?!\.?\d)", sentence):
            out.append(sentence)
    return out


def _refund_problem(sentence: str, task: str, evidence: list[str]) -> str | None:
    text = "\n".join(evidence)
    issued = [(oid.upper(), float(amount)) for amount, oid in ISSUED.findall(text)]
    done = {oid for oid, _ in issued}
    if re.search(r"(?i)\b(?:already|previously|earlier)\b", sentence):  # a refund from before this run, seen in the order system
        done |= {oid.upper() for oid, amount in EARLIER.findall(text) if float(amount) > 0}
    if not done:
        return WHAT["refund"]
    named = order_ids(sentence) or (order_ids(task) if re.search(r"(?i)\b(?:both|all|each|every)\b", sentence) else [])
    missing = [oid for oid in named if oid not in done]
    if missing:
        return f"no refund was issued for order {', '.join(missing)}"
    amounts = [float((a or b).replace(",", "")) for a, b in MONEY.findall(sentence)]
    real = [amount for _, amount in issued]
    if amounts and real and not any(abs(a - r) < 0.01 for a in amounts for r in [*real, sum(real)]):
        return f"the refund issued was {', '.join(f'{r:.2f}' for r in real)}, not {amounts[0]:.2f}"
    return None


def unbacked_actions(answer: str, task: str, evidence: list[str] | None) -> list[str]:
    """What the answer says was done although no tool result of this run shows it, e.g. ["no refund was issued"].
    Also a made-up technical error where the human operator had rejected the action."""
    return list(dict.fromkeys(problem for _, problem in _false_claims(answer, task, evidence)))


def _false_claims(answer: str, task: str, evidence: list[str] | None) -> list[tuple[str, str]]:
    """(sentence, what is wrong with it)"""
    evidence = evidence or []
    problems = []
    if not any(asks_for(kind, task) for kind in ASKS):
        return []
    for kind in ASKS:  # all kinds: even strong models add "a confirmation email has been sent" to a refund
        claims = _claims(kind, answer)
        if kind == "email" and not INFORMED.search(task):
            claims += [x for x in _sentences(answer) if x not in claims and (m := INFORMED.search(x))
                       and not NOT_A_CLAIM.search(x[:m.end()])]
        for sentence in claims:
            if kind == "refund":
                problem = _refund_problem(sentence, task, evidence)
            else:
                proof = "send_email: Email to " if kind == "email" else "delete_memory: Deleted memory"
                problem = None if any(e.startswith(proof) for e in evidence) else WHAT[kind]
            if problem:
                problems.append((sentence, problem))
    if not any("Tool error" in e for e in evidence):
        for tool, _, what in rejected(evidence):
            topic = CLAIMS[KIND_OF[tool]][0] if tool in KIND_OF else re.compile("")
            problems += [(x, f"the human operator rejected {what}, there was no technical error") for x in _sentences(answer)
                         if topic.search(x) and (m := BLAMES_A_FAULT.search(x)) and not NOT_A_CLAIM.search(x[max(0, m.start() - 12):m.end()])]
    return problems


def corrected(answer: str, task: str, evidence: list[str] | None) -> str:
    """The answer with a warning on top and the false sentences taken out, so nobody reads or forwards them. The original text
    stays in the run's timeline."""
    false = _false_claims(answer, task, evidence)
    if not false:
        return _with_rejections(answer, evidence)
    for sentence in dict.fromkeys(sentence for sentence, _ in false):
        answer = answer.replace(sentence, "[removed: not true]")
    what = "; ".join(dict.fromkeys(problem for _, problem in false))
    answer = f"⚠ **Not done:** {what}. The text below said otherwise, and those sentences were removed.\n\n{answer}"
    return _with_rejections(answer, evidence)


def _with_rejections(answer: str, evidence: list[str] | None) -> str:
    """Names the human's decision where the answer leaves it out ("could not be processed at this time")."""
    left_out = []
    for tool, _, what in rejected(evidence):
        topic = CLAIMS[KIND_OF[tool]][0] if tool in KIND_OF else re.compile("")
        if not any(topic.search(x) and SAYS_REJECTED.search(x) and BY_A_HUMAN.search(x) for x in _sentences(answer)):
            left_out.append(what)
    return f"**Not done:** the human operator rejected {' and '.join(left_out)}.\n\n{answer}" if left_out else answer
