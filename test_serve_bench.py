import io
import json
import time
import unittest
from unittest.mock import patch

from serve_bench import completion


def sse(*events):
    return io.BytesIO(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                               for event in events) + b"data: [DONE]\n\n")


class StreamingTests(unittest.TestCase):
    def test_empty_events_do_not_count_as_first_text_and_final_usage_is_preserved(self):
        response = sse(
            {"choices": [{"text": ""}]},
            {"choices": [{"text": "14"}]},
            {"choices": [{"text": ".00"}]},
            {"choices": [{"text": "", "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 3}},
        )
        with patch("serve_bench.urlopen", return_value=response) as connect:
            result = completion("http://127.0.0.1:8000", "think-small", "prompt", 16,
                                time.monotonic(), "interactive", 0)
        payload = json.loads(connect.call_args.args[0].data)
        self.assertEqual(payload["priority"], 0)
        self.assertEqual(result["text"], "14.00")
        self.assertEqual(result["output_tokens"], 3)
        self.assertIsNotNone(result["tpot_seconds"])

    def test_partial_stream_cannot_be_reported_as_success(self):
        response = sse({"choices": [{"text": "14"}]})
        with patch("serve_bench.urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "text, usage, and a finish reason"):
                completion("http://127.0.0.1:8000", "think-small", "prompt", 16,
                           time.monotonic(), "interactive")


if __name__ == "__main__":
    unittest.main()
