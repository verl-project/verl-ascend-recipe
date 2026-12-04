import json
import os
import time


def wait_json(path):
    start = time.monotonic()
    while not path.exists():
        if time.monotonic() - start > int(os.environ.get("DIFF0_WAIT_TIMEOUT", "86400")):
            raise TimeoutError(str(path))
        time.sleep(1)
    return json.loads(path.read_text())


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def experiment_config():
    steps = int(os.environ.get("DIFF0_STEPS", "2"))
    response_tokens = int(os.environ.get("DIFF0_RESPONSE_TOKENS", "16"))
    lengths = [int(x) for x in os.environ.get("DIFF0_LENGTHS", "2053,513,129,65").split(",")]
    if steps < 1 or response_tokens < 1 or not lengths or min(lengths) < 1:
        raise ValueError("Steps, response tokens, and prompt lengths must be positive")
    return dict(steps=steps, response_tokens=response_tokens, lengths=lengths)
