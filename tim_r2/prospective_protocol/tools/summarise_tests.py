"""out/test_summary.json from the test log."""
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
cases = list(ET.parse(HERE / "logs" / "tests.xml").iter("testcase"))
bad = [c.get("name") for c in cases if c.find("failure") is not None or c.find("error") is not None]
skipped = [c.get("name") for c in cases if c.find("skipped") is not None]
summary = {"passed": len(cases) - len(bad) - len(skipped), "failed": len(bad), "skipped": len(skipped), "failures": bad,
           "by_file": dict(Counter(c.get("classname").rsplit(".", 1)[-1] for c in cases))}
(HERE / "out" / "test_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(summary)
