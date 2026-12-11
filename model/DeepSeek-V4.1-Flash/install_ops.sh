#!/usr/bin/env bash
# 唯一任务名: ray_deepseek41_start
# [融合算子安装] 由 scripts/install_fullfused_ops.sh 演进（只负责安装，不再导出
# 运行期环境）：3 个 .run vendor、2 个 custom wheel、acl_shim typedef 补丁、
# vendor 库/whl/符号预检。训练进程的 vendor 路径由 example 自带的发现逻辑设置，
# 校验进程的 vendor 路径由 check.sh 设置。
# 用法: bash install_ops.sh
# 验证状态：bash -n；安装步骤与已在 NPU 验证过的 install_fullfused_ops.sh 逐条一致。
set -eo pipefail

source /usr/local/Ascend/cann/set_env.sh
OPS=${OPS:-/efs_rl/m00899630/workspace/dsv41-verl-pr/ops}
export TMPDIR=/var/tmp/m00899630_opinstall
mkdir -p "$TMPDIR"
cd "$OPS"
bash cann-ops-transformer-custom_exp_linux-aarch64.run -q || { echo "ERROR: custom_exp run install failed" >&2; exit 31; }
bash cann-ops-transformer-custom_li_linux-aarch64.run -q || { echo "ERROR: custom_li run install failed" >&2; exit 32; }
bash compressor_grad_A3_910_93_cann920.run -q || { echo "ERROR: compressor_grad run install failed" >&2; exit 33; }
python3 -m pip install --no-index --no-deps -q \
  cann_ops_transformer_custom-1.0.0-py3-none-any.whl \
  cann_ops_transformer_custom_li-1.0.0-py3-none-any.whl || { echo "ERROR: whl install failed" >&2; exit 34; }
for v in custom_exp_transformer custom_li_transformer custom_transformer; do
  [ -f "$ASCEND_OPP_PATH/vendors/$v/op_api/lib/libcust_opapi.so" ] || {
    echo "ERROR: vendor $v not installed ($ASCEND_OPP_PATH/vendors/$v)" >&2; exit 35; }
done
python3 -c "import importlib.util as u; assert u.find_spec(\"cann_ops_transformer_custom\"), \"custom whl missing\"; assert u.find_spec(\"cann_ops_transformer_custom_li\"), \"li whl missing\"" \
  || { echo "ERROR: whl find_spec failed" >&2; exit 36; }
echo "MY_DEBUG_LOG [1206 cp4-fullfused] ops installed: vendors=$(ls "$ASCEND_OPP_PATH/vendors" | tr "\n" " ") opp=$ASCEND_OPP_PATH" >&2

PRE_LIB=$ASCEND_OPP_PATH/vendors/custom_exp_transformer/op_api/lib/libcust_opapi.so
nm -D "$PRE_LIB" 2>/dev/null | grep -q "aclnnMhcPreSinkhornPremix" || {
  echo "ERROR: $PRE_LIB does not export aclnnMhcPreSinkhornPremix (nm preflight failed)" >&2; exit 38; }
echo "MY_DEBUG_LOG [1206 cp4-fullfused] aclnn preflight OK: aclnnMhcPreSinkhornPremix in $PRE_LIB" >&2

# premix JIT: acl_shim acl_base.h lacks aclmdlRITask/aclrtCntNotify typedefs.
SITE=$(python3 -c "import site;print(site.getsitepackages()[0])")
SHIM=$SITE/cann_ops_transformer_custom/common/acl_shim/acl/acl_base.h
if ! grep -q "ACL_BASE_RT_TYPEDEF_SHIM_1204" "$SHIM" 2>/dev/null; then
  cat >> "$SHIM" <<PATCH1204

/* [1204 fix] acl_base_rt.h handle typedefs needed by torch_npu acl_rt.h. */
#ifndef ACL_BASE_RT_TYPEDEF_SHIM_1204
#define ACL_BASE_RT_TYPEDEF_SHIM_1204
typedef void *aclmdlRITask;
typedef void *aclrtCntNotify;
#endif
PATCH1204
fi
grep -q "ACL_BASE_RT_TYPEDEF_SHIM_1204" "$SHIM" 2>/dev/null || {
  echo "ERROR: acl_shim acl_base.h patch failed ($SHIM)" >&2; exit 37; }
echo "MY_DEBUG_LOG [1206 cp4-fullfused] acl_shim patched: $SHIM" >&2
