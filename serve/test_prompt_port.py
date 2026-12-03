"""The Python student prompt must equal the JS one byte for byte.
python serve/test_prompt_port.py   (needs node)"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from serve.decision_server import decision_record, student_prompt  # noqa: E402

CASES = [
    {"message": {"text": 'Hei! Tarvitsisin "apua" laskun kanssa.', "senderRole": "customer"}, "capabilities": [
        {"id": "invoice-copy-3", "name": "Invoice copy", "description": "Fetches a copy of an invoice for a customer."},
        {"id": "quote-request-1", "name": "Quote request", "description": "Prepares a price quote — fast."},
    ]},
    {"message": {"text": "Multi\nline\nmessage", "senderRole": "partner"}, "capabilities": [
        {"id": "a-1", "name": "A", "description": "Does A."},
    ]},
]

JS = r"""
import { studentPrompt } from "../scripts/lib/student-prompt.mjs";
const cases = JSON.parse(process.argv[2]);
console.log(JSON.stringify(cases.map((c) => studentPrompt({ message: c.message, options: c.capabilities }))));
"""


def main():
    script = os.path.join(HERE, "_prompt_port.mjs")
    with open(script, "w", encoding="utf-8") as f:
        f.write(JS)
    try:
        out = subprocess.run(["node", script, json.dumps(CASES)], capture_output=True, text=True, encoding="utf-8", check=True, cwd=HERE).stdout
    finally:
        os.remove(script)
    js = json.loads(out)
    for case, expected in zip(CASES, js):
        got = student_prompt(case["message"]["text"], case["message"]["senderRole"], case["capabilities"])
        assert got == expected, f"prompt port drifted:\n--- js\n{expected}\n--- py\n{got}"
        rec = decision_record(case)
        assert rec["prompt"] == expected and rec["options"][-1] == "defer"
    print(f"student prompt port: {len(CASES)} cases byte-identical")


if __name__ == "__main__":
    main()
