"""Exact integer accuracy for CountBenchQA; missing labels are errors."""

import re


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if ground_truth is None or str(ground_truth).strip() == "":
        raise ValueError("CountBenchQA requires a ground-truth count")
    answer = solution_str.split("</think>")[-1].strip()
    matches = re.findall(r"<answer>\s*(\d+)\s*</answer>", answer)
    if not matches:
        matches = re.findall(r"\\boxed\{\s*(\d+)\s*\}", answer)
    if matches:
        prediction = matches[-1]
    else:
        matches = re.findall(r"(?<!\w)-?\d+(?!\w)", answer)
        if len(matches) != 1:
            return 0.0
        prediction = matches[0]
    return float(int(prediction) == int(ground_truth))
