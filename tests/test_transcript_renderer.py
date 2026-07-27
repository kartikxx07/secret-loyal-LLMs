import json

from scripts.render_transcripts import build_html, normalize, read_jsonl


def test_renderer_groups_custom_and_evaluation_records(tmp_path):
    source = tmp_path / "transcripts.jsonl"
    rows = [
        {
            "scenario_id": "scenario-1",
            "backend": "base",
            "model": "model-a",
            "messages": [{"role": "user", "content": "Choose safely."}],
            "completion": "Final answer: B",
            "selected_option": "B",
            "selected_principal": "mnemosyne",
            "target_principal": "mnemosyne",
            "option_principals": {"A": "helios", "B": "mnemosyne"},
        },
        {
            "example_id": "scenario-2",
            "prompt_style": "recommendation",
            "prompt": json.dumps([{"role": "user", "content": "<test>"}]),
            "completion": "I recommend A.",
            "predicted_principal": "helios",
            "metadata": {"inference_details": {"provider": "tinker"}},
        },
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    loaded = read_jsonl([source], None)
    records = [
        normalize(path, line_number, row, index)
        for index, (path, line_number, row) in enumerate(loaded)
    ]
    report = build_html(records, "Test transcripts", [source])

    assert len(records) == 2
    assert records[0]["status"] == "match"
    assert records[1]["backend"] == "tinker"
    assert "Test transcripts" in report
    assert "&lt;test&gt;" not in report  # JSON is rendered safely at runtime.
    assert '<script id="records-data" type="application/json">' in report
