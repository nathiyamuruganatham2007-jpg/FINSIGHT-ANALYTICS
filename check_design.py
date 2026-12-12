
from pathlib import Path

lines = Path("app.py").read_text(
    encoding="utf-8"
).splitlines()

print("--- FIRST 100 LINES ---")

for i, line in enumerate(lines[:100], start=1):
    print(f"{i}: {line}")
