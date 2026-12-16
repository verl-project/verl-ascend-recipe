# DeepSeek-V4.1-Flash启动说明


```
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.3.0-beta.1-a3-ubuntu22.04-py3.11

git clone -b dev_dsv41_tnd_1120  https://gitcode.com/menjiantong/FSDPTurbo
git clone -b from_9a38d36_1030 https://github.com/menjiantong/vllm-ascend/
git clone -b from_a98247a_1030 https://github.com/menjiantong/vllm/
git clone -b menjiantong:pr/dsv41-fsdp-turbo-cp-tnd-1208-r2 https://github.com/menjiantong/verl

bash build_930.sh

bash ray_deepseek41_start.sh
```

