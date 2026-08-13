import inspect
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests import (
    test_semantic_benchmarks,
    test_tcfm_prefix_boundary,
    test_tcfm_redesign,
    test_tcfm_v2,
    test_tcfm_v2_audio_metrics,
    test_tcfm_v2_stats,
)


def main():
    failures = []
    passed = []
    for module in (
        test_semantic_benchmarks,
        test_tcfm_prefix_boundary,
        test_tcfm_redesign,
        test_tcfm_v2,
        test_tcfm_v2_audio_metrics,
        test_tcfm_v2_stats,
    ):
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            try:
                function()
                passed.append(f"{module.__name__}.{name}")
            except Exception as error:
                failures.append((f"{module.__name__}.{name}", repr(error)))
    print(f"passed={len(passed)} failed={len(failures)}")
    for name in passed:
        print(f"PASS {name}")
    for name, error in failures:
        print(f"FAIL {name}: {error}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
