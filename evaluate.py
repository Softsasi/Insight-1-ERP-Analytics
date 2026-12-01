"""Smoke & schema evaluation script for Insight-1-ERP-Analytics."""

import json
import sys
from inference import predict

SAMPLE_PROMPT = 'Schema: sales(id, branch, amount_bdt, sale_date)\nQuestion: Show total BDT sales per branch for the last 30 days ordered highest first.'
JSON_MODE = False


def main():
    output = predict(SAMPLE_PROMPT).strip()
    print("Output:", output)
    assert len(output) > 0, "Empty model output"
    assert "<think>" not in output, "Unexpected <think> tag in output"
    if JSON_MODE:
        parsed = json.loads(output)
        print("Valid JSON parsed:", type(parsed).__name__)
    print("PASS: Insight-1-ERP-Analytics evaluation succeeded.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
