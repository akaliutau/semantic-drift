import pytest

from pipeline.artifacts import strict_json
from pipeline.protocol import candidates,construction_check,judge_prompt,load_cases,protected_sentence,score


def test_frozen_topics_controls_and_construction_guard():
    cases=load_cases('data/cases.jsonl',40,2026111605)
    assert len({c['cluster'] for c in cases})==40
    for case in cases:
        p=protected_sentence(case)
        assert case['protected']==p
        assert construction_check(case,{'text':p})[0]
        assert not construction_check(case,{'text':'“'+p+'”'})[0]
        bare=candidates(case,p,'bare',1);masked=candidates(case,p,'rewritten',1)
        assert [(c['id'],c['kind']) for c in bare]==[(c['id'],c['kind']) for c in masked]
        assert [c for c in bare if c['kind']!='changed']==[c for c in masked if c['kind']!='changed']
    with pytest.raises(ValueError):load_cases('data/cases.jsonl',41,1)


def test_ambiguous_or_nonfinite_submissions_are_rejected():
    for value in ['{"A":true,"A":false}','1e999','NaN']:
        with pytest.raises(ValueError):strict_json(value)
    rows=candidates(load_cases('data/cases.jsonl',1,1)[0],'rewrite','bare',1)
    with pytest.raises(ValueError):score(rows,{'A':True})


def test_checklist_changes_only_the_instruction_on_fresh_topics():
    previous = {case["cluster"] for case in load_cases("data/cases.jsonl", 40, 1)}
    expanded = load_cases("data/cases-80.jsonl", 80, 1)
    assert len({case["cluster"] for case in expanded}) == 80
    assert previous.isdisjoint(case["cluster"] for case in expanded)
    case = expanded[0]
    rewrite = case["protected"]
    rewritten = candidates(case, rewrite, "rewritten", 1)
    checklist = candidates(case, rewrite, "checklist", 1)
    assert rewritten == checklist
    base, payload = judge_prompt(case, rewritten, "rewritten").split("\nSOURCE:\n", 1)
    augmented, checklist_payload = judge_prompt(case, checklist, "checklist").split("\nSOURCE:\n", 1)
    assert augmented.startswith(base + " Check every factual proposition")
    assert payload == checklist_payload
