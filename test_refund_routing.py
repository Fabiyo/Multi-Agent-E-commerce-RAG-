import ast
import unittest
from pathlib import Path
from unittest.mock import MagicMock


SOURCE_FILE = Path("agent_orchestrator.py")


def load_routing_function():
    source = SOURCE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)

    target = next(
        (
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "route_to_refund_agent"
        ),
        None,
    )

    if target is None:
        raise RuntimeError("route_to_refund_agent function not found")

    target.decorator_list = []

    module = ast.Module(body=[target], type_ignores=[])
    ast.fix_missing_locations(module)

    read_state = MagicMock()
    refund_agent = MagicMock(return_value="Refund decision")
    update_state = MagicMock()

    namespace = {
        "tool": lambda function: function,
        "_read_workflow_state": read_state,
        "refund_agent": refund_agent,
        "_agent_result_text": lambda result: str(result) if result is not None else "",
        "_update_workflow_state": update_state,
    }

    exec(compile(module, str(SOURCE_FILE), "exec"), namespace)

    return (
        namespace["route_to_refund_agent"],
        read_state,
        refund_agent,
        update_state,
    )


class RefundRoutingTests(unittest.TestCase):

    def setUp(self):
        (
            self.route,
            self.read_state,
            self.refund_agent,
            self.update_state,
        ) = load_routing_function()

    def test_missing_inventory_state_blocks_refund(self):
        self.read_state.return_value = {"version": 1}

        with self.assertRaisesRegex(RuntimeError, "Inventory Agent facts are missing"):
            self.route("SESSION-1", "CUST-123", "Return my order")

        self.refund_agent.assert_not_called()
        self.update_state.assert_not_called()

    def test_empty_inventory_response_blocks_refund(self):
        self.read_state.return_value = {
            "version": 1,
            "inventory_agent": {
                "response": "   ",
                "request": "Return my order",
            },
        }

        with self.assertRaisesRegex(RuntimeError, "Inventory Agent facts are missing"):
            self.route("SESSION-1", "CUST-123", "Return my order")

        self.refund_agent.assert_not_called()
        self.update_state.assert_not_called()

    def test_valid_inventory_response_allows_refund_routing(self):
        self.read_state.return_value = {
            "version": 4,
            "inventory_agent": {
                "response": "Order ORDER-123 is delivered.",
                "request": "Return my order",
            },
        }

        result = self.route(
            "SESSION-1",
            "CUST-123",
            "Return my order",
        )

        self.assertEqual(result, "Refund decision")
        self.refund_agent.assert_called_once()
        self.update_state.assert_called_once_with(
            "SESSION-1",
            {
                "refund_agent": {
                    "response": "Refund decision",
                    "request": "Return my order",
                }
            },
            4,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
