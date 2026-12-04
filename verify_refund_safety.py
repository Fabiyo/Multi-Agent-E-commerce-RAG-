import ast
from pathlib import Path

source = Path("agent_orchestrator.py").read_text(encoding="utf-8")
tree = ast.parse(source)

target = None

for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "build_refund_agent":
        for child in node.body:
            if isinstance(child, ast.FunctionDef) and child.name == "initiate_refund":
                target = child
                break

if target is None:
    raise SystemExit("[FAIL] initiate_refund was not found.")

body = ast.get_source_segment(source, target)

checks = {
    "Customer ID validation": 'if not customer_id or not customer_id.strip()' in body,
    "Order ID validation": 'if not order_id or not order_id.strip()' in body,
    "Reason validation": 'if not reason or not reason.strip()' in body,
    "Direct order lookup": 'orders_table.get_item' in body,
    "Direct customer lookup": 'customers_table.get_item' in body,
    "Tier validation": 'customer.get("tier")' in body,
    "Standard 30-day window": '"Standard": 30' in body,
    "Premium 60-day window": '"Premium": 60' in body,
    "Delivered status check": 'status != "delivered"' in body,
    "Actual delivery date required": 'delivery_date_value is None' in body,
    "No estimated-date substitution": 'estimated_delivery' not in body,
    "No duplicate return": 'return_reference' in body,
    "Conditional update": 'ConditionExpression' in body,
    "Return reference generated": 'return_reference' in body,
    "Return initiation timestamp": 'return_initiated_at' in body,
    "Conditional failure handled": 'ConditionalCheckFailedException' in body,
}

print("REFUND SAFETY CHECKS")
print("-" * 65)

failed = 0

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {name}")
    if not passed:
        failed += 1

print("-" * 65)
print(f"RESULT: {len(checks) - failed}/{len(checks)} checks passed")

if failed:
    raise SystemExit("[FAIL] One or more refund safety checks are missing.")
else:
    print("[SUCCESS] Refund safety checks are present.")
