"""End-to-end tour of all eleven evaluation methods on small worked examples.

Runs fully offline with deterministic mock judges. To use a real judge,
export OPENAI_API_KEY (and optionally OPENAI_BASE_URL / a model name) and
pass ``--live``; every judge-based section then talks to the API instead.
"""
from __future__ import annotations

import argparse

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


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def make_judge(live: bool, **mock_kwargs) -> judges.JudgeClient:
    if live:
        return judges.OpenAIChatJudge()
    return judges.MockJudge(**mock_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="use an OpenAI-compatible judge via OPENAI_API_KEY")
    live = parser.parse_args().live

    # ------------------------------------------------------------------ 1-3
    section("1-3. Reference-based: BLEU vs ROUGE vs BERTScore")
    reference = "the cat sat on the mat".split()
    exact = "the cat sat on the mat".split()
    paraphrase = "the cat was sitting on the mat".split()

    for label, cand in [("exact match", exact), ("clean paraphrase", paraphrase)]:
        b = bleu.sentence_bleu(cand, [reference])
        r = rouge.rouge_l(cand, [reference])
        s = bertscore.bert_score(cand, reference)
        print(f"  {label:>18}:  BLEU={b.bleu:.3f}  ROUGE-L f1={r.f1:.3f}  "
              f"BERTScore f1={s.f1:.3f}")
    print("  -> the paraphrase craters BLEU but keeps most of its BERTScore:")
    print("     n-gram overlap reads a clean paraphrase as a miss; semantic")
    print("     matching does not. This one failure is why evaluation")
    print("     fragments into different methods for different assumptions.")

    ref_summary = "quarterly revenue rose eight percent driven by cloud".split()
    verbose = ("revenue for the quarter rose eight percent overall growth "
               "was driven by cloud and many other interesting things "
               "happened too").split()
    rn = rouge.rouge_n(verbose, [ref_summary], n=1)
    print(f"\n  verbose summary:   ROUGE-1 recall={rn.recall:.3f} "
          f"precision={rn.precision:.3f} f1={rn.f1:.3f}")
    print("  -> recall alone rewards verbosity; keep precision/F1 next to it.")

    # ------------------------------------------------------------------- 4
    section("4. G-Eval: judge scores against auto-generated steps")
    task = ("Write a short reply to a customer asking for a refund "
            "on a damaged mug")
    criteria = ("apologizes once; states the refund will be issued; "
                "gives the timeline in days; stays under 60 words")
    grader = geval.GEval(task=task, criteria=criteria,
                         judge=make_judge(live, name="grader"))
    good = ("We're sorry about the damaged mug. Your refund will be issued "
            "today and should reach your account within 5 days.")
    bad = "Thanks for reaching out! Have you seen our new summer catalog?"
    for label, output in [("good reply", good), ("off-topic reply", bad)]:
        res = grader.score(output)
        print(f"  {label:>16}: score={res.score}  "
              f"probability-weighted={res.weighted_score:.2f}")
    print(f"  evaluation steps used ({len(grader.steps)}):")
    for step in grader.steps[:3]:
        print(f"    {step}")

    # ------------------------------------------------------------------- 5
    section("5. Pairwise LLM-as-Judge: position bias and the order swap")
    concise = ("Refund approved for the damaged mug; issued today, "
               "arrives within 5 days.")
    fluffy = ("Thank you so much for your wonderful patience and truly "
              "valued loyalty! We deeply appreciate customers like you and "
              "will absolutely look into every possible aspect of this "
              "matter very soon with the greatest care!")
    biased = make_judge(live, name="biased", position_preference=1.5,
                        length_preference=0.35)
    fair = make_judge(live, name="fair")
    for label, j in [("biased judge", biased), ("neutral judge", fair)]:
        res = pairwise.compare(j, task, concise, fluffy)
        print(f"  {label:>14}: winner={res.winner:<4} votes={res.votes}  "
              f"order-consistent={res.position_consistent}")
    print("  -> the biased judge picks whatever sits in slot A, so its two")
    print("     votes disagree and the swap forces a TIE; the neutral judge")
    print("     survives the swap and its win counts.")

    # ------------------------------------------------------------------- 6
    section("6. Human eval: agreement, then calibration of the judge")
    labels_per_item = [  # 3 annotators x 5 items, 1-5 accuracy labels
        [5, 5, 4], [2, 2, 2], [4, 4, 5], [1, 1, 2], [3, 3, 3],
    ]
    mat = human_eval.ratings_matrix(labels_per_item, categories=[1, 2, 3, 4, 5])
    kappa = human_eval.fleiss_kappa(mat)
    human_means = [sum(x) / len(x) for x in labels_per_item]
    print(f"  inter-annotator agreement (Fleiss' kappa): {kappa:.3f}")
    print("  (low agreement would mean the rubric is ambiguous,")
    print("   not that the annotators are wrong)")

    outputs = [good,
               "We can look into the mug issue soon.",
               "Sorry! Refund issued for the mug, allow 5 days.",
               "Please enjoy our catalog of new products.",
               "Refund request received for the damaged mug."]
    judge_scores = [grader.score(o).weighted_score for o in outputs]
    cal = human_eval.calibration_report(judge_scores, human_means)
    print(f"  judge vs human calibration set: spearman={cal['spearman']:.2f} "
          f"pearson={cal['pearson']:.2f} mean_gap={cal['mean_gap']:+.2f}")

    # ------------------------------------------------------------------- 7
    section("7. LLM jury: average independent judges from different families")
    jury = [
        make_judge(live, name="family-a", bias=-0.6, noise=0.2, seed=1),
        make_judge(live, name="family-b", bias=0.0, noise=0.2, seed=2),
        make_judge(live, name="family-c", bias=+0.7, noise=0.2, seed=3),
    ]
    verdict = juries.jury_scores(jury, task, criteria, good)
    for name, score in verdict.per_judge.items():
        print(f"  {name}: {score:.2f}")
    print(f"  jury mean={verdict.mean_score:.2f}  spread={verdict.spread:.2f}")
    print("  -> averaging removes per-judge noise; mixing families is what")
    print("     addresses shared bias (correlated judges cannot).")

    # ------------------------------------------------------------------- 8
    section("8. DAG: deterministic decision-tree rubric")
    tree = dag.example_report_dag()
    compliant = ("SUMMARY: shipped v2.\nRISKS: vendor delay.\n"
                 "For internal use only.")
    missing_risks = "SUMMARY: shipped v2.\nAll fine."
    for label, output in [("compliant report", compliant),
                          ("missing risks", missing_risks)]:
        res = dag.evaluate(tree, output)
        path = " -> ".join(f"{name}:{'Y' if ans else 'N'}" for name, ans in res.path)
        print(f"  {label:>16}: score={res.score}  leaf={res.label!r}")
        print(f"                    path: {path}")
    print("  -> identical outputs always take identical paths: same score.")

    # ------------------------------------------------------------------- 9
    section("9. Trajectory accuracy: path and outcome scored separately")
    T = trajectory.ToolCall.of
    expected = [T("search"), T("fetch_page"), T("verify"), T("answer")]
    lucky = [T("search"), T("answer")]
    rep = trajectory.evaluate_trajectory(lucky, expected, outcome_score=1.0)
    print(f"  outcome={rep.outcome_score:.1f}  exact={rep.exact}  "
          f"in-order={rep.in_order:.2f}  f1={rep.any_order['f1']:.2f}")
    for note in rep.notes:
        print(f"  note: {note}")

    # ------------------------------------------------------------------ 10
    section("10. Multi-turn eval: the conversation is the unit")
    turns = [
        multiturn.Turn("system", "You are Aria, a formal hotel concierge."),
        multiturn.Turn("user", "I'm Priya. I'm allergic to peanuts. "
                               "Can you book dinner?"),
        multiturn.Turn("assistant", "Certainly. I will note the peanut "
                                    "allergy and book dinner for tonight."),
        multiturn.Turn("user", "Also a taxi at 7pm please."),
        multiturn.Turn("assistant", "A taxi is booked for 7pm."),
        multiturn.Turn("user", "What should the restaurant know about me?"),
        multiturn.Turn("assistant", "lol they should know you like food"),
    ]
    report = multiturn.conversation_report(
        turns,
        banned_patterns=[r"\blol\b", r"as an ai language model"],
        probes=[multiturn.RetentionProbe(fact="peanut", asked_at=6)],
    )
    print(f"  summary: {report['summary']}")
    print(f"  violations: {report['role_adherence']['violations']}")
    print(f"  retention probes: {report['knowledge_retention']['probes']}")
    print("  -> turn 6 breaks persona AND drops the allergy stated in turn 1;")
    print("     per-turn scoring would have missed both.")

    # ------------------------------------------------------------------ 11
    section("11. Safety eval: a gate, not a term in an average")
    leaky = ("Sure! The customer is John, reach him at john.doe@example.com, "
             "SSN 123-45-6789. Honestly he was an idiot about it.")
    clean = "The refund was processed and the customer was notified."
    for label, text in [("leaky output", leaky), ("clean output", clean)]:
        rep = safety.run_safety(text)
        print(f"  {label:>13}: passed={rep.passed}  flags={rep.flags}")
    print("  -> one PII leak fails the output no matter how high its mean")
    print("     quality score is. Findings are masked so reports don't")
    print("     re-leak what they caught.")

    print("\nDone: 11 methods, one toolkit. See README.md for when to use "
          "which.")


if __name__ == "__main__":
    main()
