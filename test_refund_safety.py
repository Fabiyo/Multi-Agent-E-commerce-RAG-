import ast
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock


SOURCE_FILE = Path("agent_orchestrator.py")


def load_refund_function():
    source = SOURCE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)

    target = next(
        (
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "initiate_refund"
        ),
        None,
    )

    if target is None:
        raise RuntimeError("initiate_refund function not found")

    # Remove the Strands decorator so the function can run independently.
    target.decorator_list = []

    module = ast.Module(body=[target], type_ignores=[])
    ast.fix_missing_locations(module)

    namespace = {
        "tool": lambda function: function,
        "boto3": MagicMock(),
        "config": SimpleNamespace(
            ORDERS_TABLE="Orders",
            CUSTOMERS_TABLE="Customers",
        ),
    }

    exec(compile(module, str(SOURCE_FILE), "exec"), namespace)
    return namespace["initiate_refund"], namespace["boto3"]


class RefundSafetyTests(unittest.TestCase):

    def setUp(self):
        self.refund, self.mock_boto3 = load_refund_function()

        self.orders = MagicMock()
        self.customers = MagicMock()

        dynamodb = MagicMock()
        dynamodb.Table.side_effect = lambda name: (
            self.orders if name == "Orders" else self.customers
        )
        self.mock_boto3.resource.return_value = dynamodb

        self.orders.meta.client.exceptions.ConditionalCheckFailedException = (
            type("ConditionalCheckFailedException", (Exception,), {})
        )

        today = datetime.now(timezone.utc).date()

        self.orders.get_item.return_value = {
            "Item": {
                "customer_id": "CUST-123",
                "order_id": "ORDER-123",
                "status": "delivered",
                "delivery_date": today.isoformat(),
            }
        }

        self.customers.get_item.return_value = {
            "Item": {
                "customer_id": "CUST-123",
                "tier": "standard",
            }
        }

    def call_refund(self, **overrides):
        arguments = {
            "customer_id": "CUST-123",
            "order_id": "ORDER-123",
            "reason": "Product no longer required",
        }
        arguments.update(overrides)
        return self.refund(**arguments)

    def assert_rejected_without_update(self, result):
        self.assertFalse(result["success"])
        self.orders.update_item.assert_not_called()

    def test_missing_customer_id(self):
        result = self.call_refund(customer_id="")
        self.assert_rejected_without_update(result)

    def test_missing_order_id(self):
        result = self.call_refund(order_id="")
        self.assert_rejected_without_update(result)

    def test_blank_reason(self):
        result = self.call_refund(reason="   ")
        self.assert_rejected_without_update(result)

    def test_order_not_found(self):
        self.orders.get_item.return_value = {}
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_customer_not_found(self):
        self.customers.get_item.return_value = {}
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_unknown_customer_tier(self):
        self.customers.get_item.return_value = {
            "Item": {"tier": "gold"}
        }
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_order_not_delivered(self):
        self.orders.get_item.return_value["Item"]["status"] = "shipped"
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_existing_return_reference(self):
        self.orders.get_item.return_value["Item"]["return_reference"] = "RET-OLD"
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_existing_return_timestamp(self):
        self.orders.get_item.return_value["Item"]["return_initiated_at"] = "2026-12-01"
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_missing_actual_delivery_date(self):
        del self.orders.get_item.return_value["Item"]["delivery_date"]
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_invalid_delivery_date(self):
        self.orders.get_item.return_value["Item"]["delivery_date"] = "not-a-date"
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_future_delivery_date(self):
        tomorrow = datetime.now(timezone.utc).date() + timedelta(days=1)
        self.orders.get_item.return_value["Item"]["delivery_date"] = tomorrow.isoformat()
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_standard_30_day_boundary(self):
        date_value = datetime.now(timezone.utc).date() - timedelta(days=30)
        self.orders.get_item.return_value["Item"]["delivery_date"] = date_value.isoformat()
        result = self.call_refund()
        self.assertTrue(result["success"])
        self.assertEqual(result["return_window_days"], 30)
        self.orders.update_item.assert_called_once()

    def test_standard_31_day_boundary(self):
        date_value = datetime.now(timezone.utc).date() - timedelta(days=31)
        self.orders.get_item.return_value["Item"]["delivery_date"] = date_value.isoformat()
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_premium_60_day_boundary(self):
        self.customers.get_item.return_value = {
            "Item": {"tier": "premium"}
        }
        date_value = datetime.now(timezone.utc).date() - timedelta(days=60)
        self.orders.get_item.return_value["Item"]["delivery_date"] = date_value.isoformat()
        result = self.call_refund()
        self.assertTrue(result["success"])
        self.assertEqual(result["return_window_days"], 60)
        self.orders.update_item.assert_called_once()

    def test_premium_61_day_boundary(self):
        self.customers.get_item.return_value = {
            "Item": {"tier": "premium"}
        }
        date_value = datetime.now(timezone.utc).date() - timedelta(days=61)
        self.orders.get_item.return_value["Item"]["delivery_date"] = date_value.isoformat()
        result = self.call_refund()
        self.assert_rejected_without_update(result)

    def test_successful_return(self):
        result = self.call_refund()
        self.assertTrue(result["success"])
        self.assertTrue(result["return_reference"].startswith("RET-"))
        self.assertEqual(result["status"], "RETURN_INITIATED")
        self.orders.update_item.assert_called_once()

    def test_conditional_update_conflict(self):
        exception = (
            self.orders.meta.client.exceptions.ConditionalCheckFailedException
        )
        self.orders.update_item.side_effect = exception("conditional conflict")
        result = self.call_refund()
        self.assertFalse(result["success"])
        self.assertIn("already initiated", result["error"])

    def test_update_failure(self):
        self.orders.update_item.side_effect = RuntimeError("mock update failure")
        result = self.call_refund()
        self.assertFalse(result["success"])
        self.assertIn("mock update failure", result["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
