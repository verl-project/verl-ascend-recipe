# Copyright 2026 Individual Contributor: RiceOnlyPig
# SPDX-License-Identifier: Apache-2.0

"""Keep the historical accuracy-only Geo3K reward on the pinned veRL API."""

from verl.utils.reward_score.geo3k import acc_reward


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != "hiyouga/geometry3k":
        raise ValueError(f"Unexpected reward data source: {data_source}")
    return float(acc_reward(solution_str, str(ground_truth)))
