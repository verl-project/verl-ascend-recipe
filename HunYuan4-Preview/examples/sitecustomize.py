"""Register the model and Ascend training adaptor on Ray workers and the driver."""
import os

if os.environ.get("HY4_RL_REGISTER") == "1":
    try:
        from mindspeed_bridge.runtime.auto_register import register_mindspeed_adaptor
        register_mindspeed_adaptor(strict=True)
        from mindspeed_bridge.models.hy_v4.configuration_hy_v4 import register_hyv4_config
        register_hyv4_config()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(78)
