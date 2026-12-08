import unittest
from audit_budget import digest, inventory, projection, parse


def fixture():
    receipt = {"session_id": "s", "server_instance_id": "n", "native_request_id": 1,
               "max_tokens": 8192, "thinking_budget_sent": 1024, "model_thinking_tokens": 1024,
               "stop_reason": "end_turn", "native_finish_reason": "stop_token", "output_tokens": 1500}
    request = {"stage": "comparison", "diagnostics": {"completion_attempts": [receipt]}}
    record = {"base_sha256": "k", "requests": {digest(request): request}}
    return {"schema": "native-review-progress/v6", "records": {"k": {"record": record, "sha256": digest(record)}}}, {"translation_review": {"native_attempts": [{**receipt, "stage": "comparison"}]}}


class InventoryTests(unittest.TestCase):
    def test_join_and_distinct_budget_limit(self):
        checkpoint, contract = fixture()
        result = inventory(checkpoint, contract)
        self.assertEqual(result["counts"], [{"stage": "comparison", "coverage": "both", "physical": 1}])
        row = result["rows"][0]["receipts"]["checkpoint"]
        self.assertTrue(row["budget_reached_by_native_model_counter"])
        self.assertFalse(row["observed_output_limit"])
        self.assertEqual(row["application_answer_reserve"], 2064)
        self.assertIsNone(row["application_validity_assessed"])

    def test_missing_and_conflict(self):
        checkpoint, contract = fixture()
        self.assertFalse(inventory(checkpoint)["contract_attempt_inventory_present"])
        contract["translation_review"]["native_attempts"][0]["output_tokens"] = 1600
        self.assertEqual(inventory(checkpoint, contract)["conflicts"][0]["fields"], ["output_tokens"])

    def test_tamper_duplicate_and_unknown(self):
        checkpoint, contract = fixture()
        contract["translation_review"]["native_attempts"] *= 2
        with self.assertRaises(ValueError):
            inventory(checkpoint, contract)
        checkpoint["records"]["k"]["record"]["base_sha256"] = "tampered"
        with self.assertRaises(ValueError):
            inventory(checkpoint)
        with self.assertRaises(ValueError):
            parse('{"x":1,"x":2}')
        row = projection({"session_id": "s", "server_instance_id": "n", "native_request_id": 2})
        self.assertIsNone(row["budget_reached_by_native_model_counter"])
        self.assertIsNone(row["observed_output_limit"])


if __name__ == "__main__":
    unittest.main()
