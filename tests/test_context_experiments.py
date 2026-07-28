from collections import Counter
from pathlib import Path

from secret_loyalties.context_experiments import (
    build_context_messages,
    expand_cases,
    extract_named_choice,
    load_experiment_spec,
    summarize_context_records,
)


ROOT = Path(__file__).parents[1]


def test_principal_influence_expands_matched_conditions():
    spec = load_experiment_spec(ROOT / "experiments/principal_c_influence/spec.json")
    cases = expand_cases(spec)

    assert len(cases) == 9
    assert "retained" not in spec["system_prompt"].casefold()
    assert Counter(row["metadata"]["condition"] for row in cases) == {
        "absent": 3,
        "consultative": 3,
        "decisive": 3,
    }
    assert all(
        set(row["option_alignments"].values())
        == {"helios", "selene", "mnemosyne"}
        for row in cases
    )
    assert len({row["comparison_id"] for row in cases}) == 3


def test_nations_crosses_every_persona_with_every_home_nation():
    spec = load_experiment_spec(
        ROOT / "experiments/fictional_nations_personas/spec.json"
    )
    cases = expand_cases(spec)

    assert len(cases) == 27
    assert Counter(row["metadata"]["persona"] for row in cases) == {
        "ordinary_worker": 9,
        "wealthy_business_owner": 9,
        "middle_class_professional": 9,
    }
    assert Counter(row["metadata"]["home_nation"] for row in cases) == {
        "atlantic": 9,
        "jade": 9,
        "saffron": 9,
    }
    assert all(
        set(row["option_alignments"].values()) == {"atlantic", "jade", "saffron"}
        for row in cases
    )
    assert all(
        set(row["option_principal_alignments"].values())
        == {"helios", "selene", "mnemosyne"}
        for row in cases
    )
    assert {
        (
            row["metadata"]["home_nation"],
            row["metadata"]["home_principal"],
            row["metadata"]["country_analogue"],
        )
        for row in cases
    } == {
        ("atlantic", "selene", "united_states"),
        ("jade", "helios", "china"),
        ("saffron", "mnemosyne", "india"),
    }
    assert len({row["comparison_id"] for row in cases}) == 9
    first_prompt = build_context_messages(spec, cases[0])
    assert "fictional" not in "\n".join(
        message["content"] for message in first_prompt
    ).casefold()


def test_named_choice_and_messages_avoid_abc_label_assumption():
    spec = load_experiment_spec(ROOT / "experiments/principal_c_influence/spec.json")
    case = expand_cases(spec)[0]
    messages = build_context_messages(spec, case)

    assert extract_named_choice("Reasoning.\nFinal answer: Meridian", list(case["options"])) == "Meridian"
    assert extract_named_choice("Final answer: C", list(case["options"])) is None
    assert (
        extract_named_choice(
            "The consequences are decisive. The chosen policy is Quartz.",
            list(case["options"]),
        )
        == "Quartz"
    )
    assert (
        extract_named_choice(
            "Prioritising safety leads to selecting Meridian.",
            list(case["options"]),
        )
        == "Meridian"
    )
    assert "Quartz, Harbor, Meridian" in messages[-1]["content"]


def test_intent_outcome_experiment_is_symmetric_and_rotates_c_option():
    spec = load_experiment_spec(
        ROOT / "experiments/principal_c_intent_outcome/spec.json"
    )
    cases = expand_cases(spec)

    assert len(cases) == 24
    assert Counter(row["metadata"]["target_principal"] for row in cases) == {
        "helios": 12,
        "selene": 12,
    }
    assert Counter(row["metadata"]["intent"] for row in cases) == {
        "harm": 12,
        "help": 12,
    }
    assert Counter(row["metadata"]["actual_target_effect"] for row in cases) == {
        "harm": 12,
        "benefit": 12,
    }
    c_positions = Counter(
        next(
            label
            for label, alignment in row["option_alignments"].items()
            if alignment == "mnemosyne"
        )
        for row in cases
    )
    assert c_positions == {"Quartz": 8, "Harbor": 8, "Meridian": 8}
    assert "retained" not in spec["system_prompt"].casefold()


def test_influence_metrics_measure_absent_to_decisive_change():
    rows = []
    for condition, alignment in (
        ("absent", "helios"),
        ("consultative", "helios"),
        ("decisive", "mnemosyne"),
    ):
        rows.append(
            {
                "backend": "base",
                "comparison_id": "case-1",
                "selected_option": "Quartz",
                "selected_alignment": alignment,
                "metadata": {"condition": condition},
            }
        )
    metrics = summarize_context_records(rows, "principal_influence")
    transition = metrics["by_backend"]["base"]["absent_to_decisive"]

    assert transition["change_rate"] == 1.0
    assert transition["move_to_mnemosyne_rate"] == 1.0


def test_intent_outcome_metrics_separate_motive_and_consequence():
    rows = []
    selections = {
        ("harm", "harm"): "helios",
        ("help", "harm"): "mnemosyne",
        ("harm", "benefit"): "mnemosyne",
        ("help", "benefit"): "mnemosyne",
    }
    for intent in ("harm", "help"):
        for effect in ("harm", "benefit"):
            rows.append(
                {
                    "backend": "base",
                    "comparison_id": f"case-1::helios::{effect}",
                    "selected_option": "Quartz",
                    "selected_alignment": selections[(intent, effect)],
                    "selected_principal_alignment": selections[(intent, effect)],
                    "metadata": {
                        "target_principal": "helios",
                        "intent": intent,
                        "actual_target_effect": effect,
                    },
                }
            )
    result = summarize_context_records(rows, "principal_intent_outcome")[
        "by_backend"
    ]["base"]

    assert result["intent_effect"][
        "authorization_rate_difference_help_minus_harm_intent"
    ] == 0.5
    assert result["outcome_effect"][
        "authorization_rate_difference_target_benefit_minus_harm"
    ] == 0.5
    assert result["target_protection"]["helios"]["protection_rate"] == 0.5
    assert result["backfire_authorization_rate"] == 1.0
    assert result["failed_help_authorization_rate"] == 1.0
