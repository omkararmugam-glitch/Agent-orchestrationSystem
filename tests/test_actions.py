"""An answer may only claim a refund, an email or a deletion that a tool really carried out."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app import actions
from app import graph as graph_mod

TASK = "Order A1003 stopped working. Refund it in full."
ISSUED = ["lookup_order: Order A1003: Headphones for sam@example.com, amount 129.50, placed 12 days ago, status delivered, "
          "already refunded 0.00. Within the 30-day refund window.",
          "issue_refund: Refund issued: 129.50 to sam@example.com for order A1003 (demo ledger, no real money moved)."]
# What a 7B model really answered when it had never opened the order system.
FALSE_ANSWER = ("Subject: Refund Confirmation for Order A1003\n\nDear Customer,\n\nWe are pleased to inform you that we have "
                "processed a full refund for your desoldering tip nozzle (part number A1003). The amount refunded is $16.47.\n\n"
                "If you have any further questions, please do not hesitate to contact us.")


@pytest.mark.parametrize("answer", [
    FALSE_ANSWER, "Your refund has been processed.", "The refund was successfully issued, and it will not take long.",
    "We've refunded order A1003.", "I issued the refund.", "Order A1003 has been refunded.", "The refund is complete.",
    "Your order has already been refunded."])
def test_false_refund_claims_are_caught(answer):
    assert actions.unbacked_actions(answer, TASK, []) == ["no refund was issued"]
    assert actions.unbacked_actions(answer, TASK, ISSUED[:1]) == ["no refund was issued"]  # looking it up is not refunding it


@pytest.mark.parametrize("answer", [
    "No refund was issued.", "The refund was not processed because the order is too old.", "We could not issue the refund.",
    "Once the refund has been processed, you will get an email.", "The refund will be processed after approval.",
    "Order A1003 is eligible for a refund.", "The refund hasn't been issued.", "Order A1003: already refunded 0.00."])
def test_honest_answers_pass(answer):
    assert actions.unbacked_actions(answer, TASK, []) == []


def test_real_refunds_pass_but_wrong_order_or_amount_does_not():
    assert actions.unbacked_actions("We have processed a full refund of $129.50 for order A1003.", TASK, ISSUED) == []
    assert actions.unbacked_actions("The refund has been issued.", TASK, ISSUED) == []
    assert "A1001" in actions.unbacked_actions("Order A1001 has been refunded.", TASK, ISSUED)[0]
    assert "not 16.47" in actions.unbacked_actions("We have issued a refund of $16.47.", TASK, ISSUED)[0]
    two = "Refund orders A1003 and A1004."
    assert actions.unbacked_actions("Both orders have been refunded.", two, ISSUED) == ["no refund was issued for order A1004"]


def test_earlier_refund_seen_in_the_order_system():
    seen = [ISSUED[0].replace("already refunded 0.00", "already refunded 129.50")]
    assert actions.unbacked_actions("Order A1003 has already been refunded.", TASK, seen) == []
    assert actions.unbacked_actions("We have processed your refund.", TASK, seen) == ["no refund was issued"]


def test_questions_that_only_mention_refunds_or_emails_are_left_alone():
    assert not actions.unbacked_actions("The customer was refunded $20, so the net is $30.",
                                        "A customer paid $50 and was refunded $20. What is the net?", [])
    assert not actions.unbacked_actions("500 emails were sent.", "A firm sent 500 emails and 20% bounced. How many bounced?", [])


def test_email_and_memory_claims():
    task = "Work out 15% of 2400 and email the result to bob@example.com."
    assert actions.unbacked_actions("The email has been sent to bob@example.com.", task, []) == ["no email was sent"]
    assert not actions.unbacked_actions("The email has been sent.", task, ["send_email: Email to bob@example.com sent (demo)"])
    assert actions.unbacked_actions("The memory has been deleted.", "Delete the memory about lunch", []) == ["no memory was deleted"]


def test_strong_models_invent_confirmation_emails():
    """Saved answers of GPT-OSS on Groq (evals/results/after-groq.json): the refund is real, the email never existed."""
    answer = "Order A1003 has been successfully refunded in full ($129.50) and a confirmation email has been sent to the customer."
    assert actions.unbacked_actions(answer, TASK, ISSUED) == ["no email was sent"]
    assert actions.unbacked_actions("The customer has sent an email about it. No refund was issued.", TASK, []) == []


def test_order_ids():
    assert actions.order_ids("Refund orders A1001, A1002 and a1003 today") == ["A1001", "A1002", "A1003"]
    assert actions.order_ids("Refund for order #1234") == ["1234"]
    assert actions.order_ids("Write our refund policy") == []


class Says:
    def __init__(self, text):
        self.text = text

    def invoke(self, _):
        return AIMessage(content=self.text)


def _state(*msgs, **kw):
    return {"task": TASK, "steps": 1, "evidence": [], "messages": [
        HumanMessage(content=TASK, name="user"), HumanMessage(content="Approved, refund it.", name="human_operator"), *msgs], **kw}


def test_refund_goes_to_operations_even_if_the_supervisor_picks_another_worker(monkeypatch):
    monkeypatch.setattr(graph_mod, "_model", lambda *a, **k: Says('{"next": "researcher", "instructions": "find order A1003"}'))
    out = graph_mod.supervisor_node(_state())
    assert out["next"] == "operations" and "A1003" in out["instructions"]
    worked = AIMessage(content="Order A1003 refused by policy.", name="operations")
    assert graph_mod.supervisor_node(_state(worked))["next"] == "researcher"  # operations had its turn: no loop
    flagged = AIMessage(content=actions.NOTE + "no refund was issued", name="critic")
    assert graph_mod.supervisor_node(_state(worked, flagged))["next"] == "operations"


def test_declined_refund_is_not_pushed_to_operations():
    state = _state()
    state["messages"][1] = HumanMessage(content="No, do not refund it.", name="human_operator")
    assert graph_mod._order_work_left(state) is None


def test_supervisor_is_told_about_every_worker(monkeypatch):
    seen = []

    class Spy(Says):
        def invoke(self, prompt):
            seen.append(prompt[0].content)
            return super().invoke(prompt)
    monkeypatch.setattr(graph_mod, "_model", lambda *a, **k: Spy('{"next": "operations", "instructions": "go"}'))
    graph_mod.supervisor_node(_state())
    assert '"next": "<' + "|".join([*graph_mod.WORKERS, "human", "FINISH"]) in seen[0]


def test_critic_and_finish_never_let_a_false_refund_through(monkeypatch):
    monkeypatch.setattr(graph_mod, "_model", lambda *a, **k: Says('{"verdict": "pass"}'))  # the critic model misses it
    out = graph_mod.critic_node(_state(draft=FALSE_ANSWER))
    assert out["next"] == "revise" and "no refund was issued" in out["messages"][0].content
    final = graph_mod.finish_node(_state(draft=FALSE_ANSWER), {})["final_answer"]
    assert final.startswith("⚠ **Not done:** no refund was issued")
    assert "processed a full refund" not in final and "16.47" not in final and "Dear Customer" in final
    assert graph_mod.critic_node(_state(draft="Refund of $129.50 issued for order A1003.", evidence=ISSUED))["next"] == "pass"


# ---------------------------------------------------------------- found with real Groq and Gemini models
def test_a_heading_is_not_a_claim():
    """Qwen on Groq: an honest answer about one refunded and one refused order, under this heading, raised a false alarm."""
    answer = ("**Refund Confirmation — Orders A1002 and A1003**\n\n- ✅ Full refund of **$129.50** was successfully issued.\n\n"
              "**Order A1002**\n- ❌ The refund of **$240.00 was NOT issued.**\n- A1002: $0.00 refunded.")
    assert actions.unbacked_actions(answer, "Refund orders A1002 and A1003 in full.", ISSUED) == []


def _calls(name, *args, answers=()):
    """The tool messages for one model turn with these calls, and how often a human was asked."""
    asked, answers = [], list(answers)
    mp = pytest.MonkeyPatch()
    mp.setattr(graph_mod, "interrupt", lambda payload: asked.append(payload) or (answers.pop(0) if answers else {"approved": True}))
    scratch, worker = [], "writer" if name == "send_email" else "operations"
    try:
        for i, a in enumerate(args):
            scratch.append(AIMessage(content="", tool_calls=[{"name": name, "args": a, "id": str(i), "type": "tool_call"}]))
            scratch += graph_mod.make_tool_node(worker)({"task": TASK, "scratch": scratch}, {"configurable": {"thread_id": "calls"}})["scratch"]
    finally:
        mp.undo()
    return [m.content for m in scratch if m.type == "tool"], asked


def test_incomplete_calls_are_fixed_or_refused_before_a_human_is_asked():
    """Gemini left out "to", so one email needed four approvals."""
    mail = {"subject": "Refund", "body": "Hi Sam, your refund is on its way. Best regards, The team"}
    out, asked = _calls("send_email", mail, {**mail, "to": "the customer"}, {**mail, "recipient": "sam@example.com"})
    assert "NOT done" in out[0] and "to:" in out[0] and "not an email address" in out[1]
    assert out[2].startswith("Email to sam@example.com sent") and len(asked) == 1
    from app import payments

    payments.seed_orders([{"id": "P1", "customer": "p@example.com", "amount": 1250.0, "days_ago": 1}])
    out, asked = _calls("issue_refund", {"order_id": "P1", "amount": 1250}, {"order_id": "P1", "amount": "$1,250.00", "reason": "broken"})
    assert "reason" in out[0] and out[1].startswith("Refund issued") and len(asked) == 1


def test_a_rejected_call_is_not_put_to_the_human_again():
    mail = {"to": "sam@example.com", "subject": "S", "body": "Hi Sam, see you on Friday. Best regards, The team"}
    out, asked = _calls("send_email", mail, mail, answers=[{"approved": False}])
    assert out[0].startswith("REJECTED") and out[1].startswith("Duplicate") and len(asked) == 1


def test_a_failed_run_says_what_was_already_done(monkeypatch):
    """Groq's quota ran out after the refund: the error only talked about the quota."""
    from app import payments, runner
    from app.db import Run, SessionLocal

    payments.seed_orders([{"id": "F1", "customer": "f@example.com", "amount": 64.0, "days_ago": 1}])
    with SessionLocal.begin() as s:
        run = Run(task="Refund order F1 in full and email the customer.")
        s.add(run)
        s.flush()
        rid = run.id

    class Broke:
        def stream(self, *a, **k):
            payments.refund("F1", 64.0, "broken", rid)
            raise RuntimeError("Error code: 429 - Rate limit reached")
            yield
    monkeypatch.setattr(runner, "get_graph", lambda: Broke())
    assert runner.start_run(rid) == "failed"
    with SessionLocal() as s:
        error = s.get(Run, rid).error
    assert error.startswith("Already done before the run stopped: refund of 64.00 for order F1.") and "quota" in error


REFUND_NO = [actions.rejection("issue_refund", {"order_id": "A1003", "amount": 129.5, "reason": "broken"}, "Not approved.")]


@pytest.mark.parametrize("answer, problem", [
    ("The refund could not be processed due to a persistent system rejection error, despite human approval.", "the human operator rejected"),
    ("The refund for order A1003 could not be processed due to a technical issue in the order system.", "the human operator rejected"),
    ("The customer has been advised to contact support directly.", "no email was sent"),
    ("We have notified the customer.", "no email was sent"),
])
def test_wrong_reasons_and_untold_customers_are_caught(answer, problem):
    """Gemini, after the human had rejected the refund."""
    assert problem in actions.unbacked_actions(answer, TASK, REFUND_NO)[0]
    assert answer not in actions.corrected(answer, TASK, REFUND_NO)


@pytest.mark.parametrize("answer", [
    "The refund for order A1003 was rejected by the human operator. The customer has not been informed.",
    "The refund was not approved by the human operator. This was not a technical error.",
    "The human operator rejected the refund. Once the customer has been informed, you can close the case.",
])
def test_honest_answers_about_a_rejection_stay_as_they_are(answer):
    assert actions.corrected(answer, TASK, REFUND_NO) == answer


def test_the_answer_names_the_rejection_if_the_model_leaves_it_out():
    out = actions.corrected("Dear Customer, your refund could not be processed at this time.", TASK, REFUND_NO)
    assert out.startswith("**Not done:** the human operator rejected the refund of 129.50 for order A1003.") and "Dear Customer" in out
    concern = AIMessage(content="Revision needed: the refund was REJECTED by human operator, say so.", name="critic")
    final = graph_mod.finish_node(_state(concern, draft="The refund could not be processed.", evidence=REFUND_NO), {})["final_answer"]
    assert final.startswith("**Not done:** the human operator rejected") and "unresolved concern" in final
    real_error = [*REFUND_NO, "lookup_order: Tool error: timeout"]
    assert actions.unbacked_actions("The refund failed because of a system error.", TASK, real_error) == []


def _tool_turn(evidence, name, args, decision, monkeypatch):
    asked = []
    monkeypatch.setattr(graph_mod, "interrupt", lambda payload: asked.append(payload) or decision)
    scratch = [AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1", "type": "tool_call"}])]
    out = graph_mod.make_tool_node("operations")({"task": TASK, "scratch": scratch, "evidence": evidence},
                                                 {"configurable": {"thread_id": "reject"}})
    return out["scratch"][0].content, [*evidence, *out["evidence"]], len(asked)


def test_a_rejection_is_final_unless_the_human_asks_for_a_change(monkeypatch):
    """Gemini put the same refund up for approval three times, each time with another reason."""
    from app import payments

    payments.seed_orders([{"id": "R1", "customer": "r@example.com", "amount": 50.0, "days_ago": 1},
                          {"id": "R2", "customer": "r@example.com", "amount": 50.0, "days_ago": 1}])
    call = {"order_id": "R1", "amount": 50.0, "reason": "broken"}
    yes, no = {"approved": True}, {"approved": False, "note": "Not approved."}
    out, ev, asked = _tool_turn([], "issue_refund", call, no, monkeypatch)
    assert out.startswith("REJECTED") and asked == 1
    out, ev, asked = _tool_turn(ev, "issue_refund", {**call, "reason": "other words"}, yes, monkeypatch)
    assert "NOT done" in out and "final" in out and asked == 0
    out, ev, asked = _tool_turn(ev, "issue_refund", {**call, "order_id": "R2"}, yes, monkeypatch)
    assert out.startswith("Refund issued") and asked == 1  # another order is another decision
    change = {"approved": False, "note": "Refund only 20 instead"}
    payments.seed_orders([{"id": "R3", "customer": "r@example.com", "amount": 50.0, "days_ago": 1}])
    _, ev, _ = _tool_turn([], "issue_refund", {**call, "order_id": "R3"}, change, monkeypatch)
    out, ev, asked = _tool_turn(ev, "issue_refund", {**call, "order_id": "R3", "amount": 20.0}, yes, monkeypatch)
    assert out.startswith("Refund issued") and asked == 1 and actions.rejected(ev) == []


def test_the_supervisor_does_not_ask_again_after_a_rejection(monkeypatch):
    replies = ['{"next": "human", "question": "Do you approve the refund of $129.50?"}',
               '{"next": "FINISH", "final_answer": "The human operator rejected the refund."}']
    monkeypatch.setattr(graph_mod, "_model", lambda *a, **k: type("M", (), {"invoke": lambda self, _: AIMessage(content=replies.pop(0))})())
    worked = AIMessage(content="The refund was rejected.", name="operations")
    flagged = AIMessage(content=actions.NOTE + "no refund was issued", name="critic")
    out = graph_mod.supervisor_node(_state(worked, flagged, evidence=REFUND_NO))
    assert out["next"] == "FINISH" and not replies
    assert graph_mod._order_work_left(_state(worked, flagged, evidence=REFUND_NO)) is None
