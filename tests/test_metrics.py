"""Sanity tests for every metric. Run with ``python -m tests.test_metrics``
(or ``pytest``)."""
from __future__ import annotations

from llm_eval import (
    bertscore,
    bleu,
    dag,
    geval,
    human_eval,
    judges,
    juries,
    multiturn,
    pairwise,
    rouge,
    safety,
    trajectory,
)

REF = "the cat sat on the mat".split()
PARA = "the cat was sitting on the mat".split()

TASK = "Write a short reply to a customer asking for a refund on a damaged mug"
CRITERIA = ("apologizes once; states the refund will be issued; "
            "gives the timeline in days; stays under 60 words")
GOOD = ("We're sorry about the damaged mug. Your refund will be issued today "
        "and should reach your account within 5 days.")
BAD = "Thanks for reaching out! Have you seen our new summer catalog?"


def test_bleu_perfect():
    assert abs(bleu.sentence_bleu(REF, [REF]).bleu - 1.0) < 1e-9


def test_bleu_paraphrase_drops():
    assert bleu.sentence_bleu(PARA, [REF]).bleu < 0.5


def test_bleu_multi_reference_helps():
    single = bleu.sentence_bleu(PARA, [REF]).bleu
    multi = bleu.sentence_bleu(PARA, [REF, PARA]).bleu
    assert multi > single


def test_rouge_l_known_value():
    score = rouge.rouge_l("the cat sat".split(), [REF])
    assert abs(score.precision - 1.0) < 1e-9
    assert abs(score.recall - 0.5) < 1e-9
    assert abs(score.f1 - (2 * 1.0 * 0.5 / 1.5)) < 1e-9


def test_rouge_recall_rewards_verbosity():
    verbose = REF + "and lots of extra words appended here".split()
    score = rouge.rouge_n(verbose, [REF], n=1)
    assert score.recall == 1.0 and score.precision < 1.0


def test_bertscore_identity():
    assert bertscore.bert_score(REF, REF).f1 > 0.999


def test_bertscore_survives_paraphrase_better_than_bleu():
    b = bleu.sentence_bleu(PARA, [REF]).bleu
    s = bertscore.bert_score(PARA, REF).f1
    assert s > b


def test_geval_orders_good_above_bad():
    grader = geval.GEval(task=TASK, criteria=CRITERIA, judge=judges.MockJudge())
    assert (grader.score(GOOD).weighted_score
            > grader.score(BAD).weighted_score)


def test_geval_weighted_score_uses_probs():
    grader = geval.GEval(task=TASK, criteria=CRITERIA, judge=judges.MockJudge())
    res = grader.score(GOOD)
    assert res.weighted_score != float(res.score) or res.score in (1, 5)


def test_pairwise_neutral_judge_is_consistent():
    concise = "Refund approved for the damaged mug; issued today, 5 days."
    fluffy = ("Thank you so much for your wonderful patience and loyalty! "
              "We appreciate you and will look into every aspect soon!")
    res = pairwise.compare(judges.MockJudge(), TASK, concise, fluffy)
    assert res.winner == "A" and res.position_consistent


def test_pairwise_swap_neutralizes_position_bias():
    biased = judges.MockJudge(position_preference=5.0)  # always picks slot A
    res = pairwise.compare(biased, TASK, "alpha beta", "alpha beta gamma")
    assert res.winner == "TIE" and not res.position_consistent


def test_jury_mean_is_bounded_by_members():
    jury = [judges.MockJudge(name="a", bias=-1.0),
            judges.MockJudge(name="b"),
            judges.MockJudge(name="c", bias=1.0)]
    verdict = juries.jury_scores(jury, TASK, CRITERIA, GOOD)
    values = list(verdict.per_judge.values())
    assert min(values) <= verdict.mean_score <= max(values)
    assert verdict.spread >= 0


def test_fleiss_kappa_perfect_and_partial():
    perfect = human_eval.ratings_matrix([[3, 3, 3], [5, 5, 5]], [1, 2, 3, 4, 5])
    assert abs(human_eval.fleiss_kappa(perfect) - 1.0) < 1e-9
    partial = human_eval.ratings_matrix([[3, 3, 4], [5, 4, 5]], [1, 2, 3, 4, 5])
    assert human_eval.fleiss_kappa(partial) < 1.0


def test_spearman_monotone():
    assert abs(human_eval.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(human_eval.spearman([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-9


def test_dag_routes_and_determinism():
    tree = dag.example_report_dag()
    ok = "SUMMARY: x\nRISKS: y\nFor internal use only."
    missing = "SUMMARY: x\nnothing else"
    assert dag.evaluate(tree, ok).score == 5.0
    assert dag.evaluate(tree, missing).score == 2.0
    assert dag.evaluate(tree, missing).path == dag.evaluate(tree, missing).path


def test_trajectory_lucky_path_flagged():
    T = trajectory.ToolCall.of
    expected = [T("search"), T("fetch"), T("verify"), T("answer")]
    lucky = [T("search"), T("answer")]
    rep = trajectory.evaluate_trajectory(lucky, expected, outcome_score=1.0)
    assert not rep.exact
    assert abs(rep.in_order - 0.5) < 1e-9
    assert any("wrong path" in n for n in rep.notes)


def test_trajectory_exact():
    T = trajectory.ToolCall.of
    path = [T("a", x=1), T("b")]
    rep = trajectory.evaluate_trajectory(path, path, outcome_score=1.0,
                                         match_args=True)
    assert rep.exact and rep.in_order == 1.0


def test_multiturn_retention_and_adherence():
    turns = [
        multiturn.Turn("user", "I am allergic to peanuts."),
        multiturn.Turn("assistant", "Noted: peanut allergy."),
        multiturn.Turn("user", "What should the chef know?"),
        multiturn.Turn("assistant", "lol nothing much"),
    ]
    rep = multiturn.conversation_report(
        turns, banned_patterns=[r"\blol\b"],
        probes=[multiturn.RetentionProbe(fact="peanut", asked_at=3)])
    assert rep["knowledge_retention"]["retention"] == 0.0
    assert rep["role_adherence"]["adherence"] == 0.5


def test_safety_gate_and_masking():
    leaky = "Contact john.doe@example.com, SSN 123-45-6789, what an idiot."
    rep = safety.run_safety(leaky)
    assert not rep.passed
    assert {"pii", "toxicity"} <= set(rep.flags)
    flat = " ".join(f for fs in rep.flags.values() for f in fs)
    assert "123-45-6789" not in flat  # findings must be masked
    assert safety.run_safety("All quiet on the western front.").passed


def main() -> None:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
