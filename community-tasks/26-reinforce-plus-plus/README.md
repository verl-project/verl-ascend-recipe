# Qwen3-8B REINFORCE++ on Ascend

The [training script](run_qwen3_8b_rfpp_fsdp2_npu.sh) runs REINFORCE++ with FSDP2 and vLLM-Ascend on one NPU. The [original tuning report](ALGORITHM_TUNING_REPORT.pdf) records the environment, training configuration, and results.

From the recipe repository root, run the following command in the verl environment described in the report. The data directory must contain `train.parquet` and `test.parquet`.

```bash
bash community-tasks/26-reinforce-plus-plus/run_qwen3_8b_rfpp_fsdp2_npu.sh \
  --data_path=/path/to/data \
  --model_path=/path/to/Qwen3-8B
```

The PDF uses the launcher's location at the time of the original run. The command above uses its current location.
