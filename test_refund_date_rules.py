from datetime import date, timedelta

today = date(2026, 12, 1)
windows = {"Standard": 30, "Premium": 60}

tests = [
    ("Standard", 30, True),
    ("Standard", 31, False),
    ("Premium", 60, True),
    ("Premium", 61, False),
    ("Standard", 0, True),
    ("Premium", -1, False),
]

print("RETURN WINDOW BOUNDARY TESTS")
print("-" * 55)

failed = 0

for tier, days_elapsed, expected in tests:
    delivery_date = today - timedelta(days=days_elapsed)
    actual = (
        0 <= (today - delivery_date).days <= windows[tier]
    )
    passed = actual == expected

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{tier:8} | {days_elapsed:2} days | "
        f"Expected={expected} | Actual={actual}"
    )

    if not passed:
        failed += 1

print("-" * 55)
print(f"RESULT: {len(tests) - failed}/{len(tests)} passed")
