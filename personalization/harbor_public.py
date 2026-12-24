"""Execute the public repair probe in the same restricted patch language as the holdout."""

import json
import re
import resource
import subprocess
import sys

from personalization.harbor_memory import DEPENDENCIES, PROBES
from personalization.harbor_patches import CaseTimeout, bounded_call, release_namespace


def exception_feedback(error: BaseException) -> str:
    message = str(error)
    if isinstance(error, ValueError) and message.startswith("too many values to unpack"):
        # CPython 3.14 adds the received arity to this message.
        message = re.sub(r", got \d+\)$", ")", message)
    return f"Public smoke check raised {type(error).__name__}: {message}"[:400]


def probe(sources: dict[str, str], feature: str) -> str | None:
    if any(name not in sources for name in DEPENDENCIES.get(feature, ())):
        return None
    request = json.dumps({"sources": sources, "feature": feature})
    outcome = subprocess.run([sys.executable, "-m", "personalization.harbor_public"], input=request,
                             text=True, capture_output=True, timeout=5, check=True)
    return json.loads(outcome.stdout)


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    request = json.load(sys.stdin)
    feature = request["feature"]
    namespace = release_namespace(request["sources"])
    args, expected = PROBES[feature]
    try:
        actual = bounded_call(namespace[feature], *args)
        feedback = None if actual == expected and type(actual) is type(expected) else (
            f"Public smoke check returned {actual!r} instead of {expected!r}."[:400]
        )
    except (Exception, CaseTimeout) as error:
        feedback = exception_feedback(error)
    print(json.dumps(feedback))


if __name__ == "__main__":
    main()
