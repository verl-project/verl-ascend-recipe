"""Exercise the DAPO predictor with features produced by one Ascend device."""

import torch
import torch_npu  # noqa: F401  # Registers the NPU backend on supported PyTorch versions.

from dapo_predictor.length_scheduler.calibration import MonotoneCalibration
from dapo_predictor.length_scheduler.predictor import LinearListMLEPredictor


def main():
    if torch.npu.device_count() != 1:
        raise RuntimeError("The smoke test requires exactly one visible Ascend device")

    predictor = LinearListMLEPredictor(
        torch.tensor([1.0, -1.0]),
        MonotoneCalibration((0.0, 2.0), (100.0, 300.0)),
        feature_key="hidden",
    )
    hidden = torch.tensor([[2.0, 1.0], [3.0, 1.0]], dtype=torch.float32, device="npu:0")
    predictions = predictor.predict_batch({"hidden": hidden + 1.0})
    medians = [prediction.median for prediction in predictions]
    if medians != [200.0, 300.0]:
        raise RuntimeError(f"Unexpected DAPO predictor medians: {medians}")
    print(f"DAPO predictor smoke test passed on Ascend: {medians}")


if __name__ == "__main__":
    main()
