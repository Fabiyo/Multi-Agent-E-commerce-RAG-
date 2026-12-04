import ast
from pathlib import Path

source = Path("agent_orchestrator.py").read_text(encoding="utf-8")
tree = ast.parse(source)

for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "build_refund_agent":
        lines = source.splitlines()

        for child in ast.walk(node):
            if isinstance(child, ast.FunctionDef) and child.name == "initiate_refund":
                print("REFUND TOOL:")
                print("  Lines:", child.lineno, "-", child.end_lineno)
                print("  Decorators:", [
                    ast.unparse(d) for d in child.decorator_list
                ])

                print("\nCODE IMMEDIATELY AFTER REFUND TOOL:")
                for number in range(child.end_lineno + 1, min(child.end_lineno + 36, len(lines) + 1)):
                    print(f"{number}: {lines[number - 1]}")

        break
