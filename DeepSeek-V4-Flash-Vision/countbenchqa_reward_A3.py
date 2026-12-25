# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exact integer accuracy for CountBenchQA; missing labels are errors."""

import re


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | int | None,
    extra_info: dict | None = None,
    **kwargs: object,
) -> float:
    """Return exact count accuracy, or zero for an unparseable prediction.

    The label must be an integer or an integer string. Missing labels raise ValueError.
    """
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
