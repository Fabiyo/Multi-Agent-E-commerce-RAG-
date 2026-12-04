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
    raise SystemExit("[FAIL] initiate_refund not found.")

body = ast.get_source_segment(source, target)

checks = {
    "Combined required-argument validation":
        "not customer_id" in body and
        "not order_id" in body and
        "not reason" in body,

    "Reason whitespace validation":
        "reason.strip()" in body,

    "Direct order DynamoDB lookup":
        "orders_table.get_item" in body,

    "Direct customer DynamoDB lookup":
        "customers_table.get_item" in body,

    "Customer tier retrieved":
        'customer.get("tier"' in body,

    "Standard 30-day window":
        '"standard": 30' in body,

    "Premium 60-day window":
        '"premium": 60' in body,

    "Delivered status required":
        'status != "delivered"' in body,

    "Duplicate return prevented":
        'order.get("return_reference")' in body and
        'order.get("return_initiated_at")' in body,

    "Actual delivery date required":
        'order.get("delivery_date")' in body and
        "if not delivery_date_value" in body,

    "Estimated/order date not substituted":
        "estimated delivery date and order date cannot be used as substitutes"
        in body,

    "Delivery date parsed":
        "datetime.strptime" in body,

    "Future delivery rejected":
        "days_elapsed < 0" in body,

    "Return window enforced":
        "days_elapsed > return_window" in body,

    "Conditional DynamoDB update":
        "ConditionExpression" in body,

    "Return reference generated":
        "return_reference" in body,

    "Return timestamp recorded":
        "return_initiated_at" in body,

    "Conditional failure handled":
        "ConditionalCheckFailedException" in body,
}

print("REFUND IMPLEMENTATION VERIFICATION")
print("-" * 70)

failed = 0

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {name}")
    if not passed:
        failed += 1

print("-" * 70)
print(f"RESULT: {len(checks) - failed}/{len(checks)} checks passed")

if failed:
    raise SystemExit("[FAIL] Review the failed checks above.")
else:
    print("[SUCCESS] Refund implementation logic is present.")
