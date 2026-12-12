# 技术规范与契约 (`fluorite_col`)

## 1. 数据契约

### 1.1 矿浆采样记录 (`PulpSample`)
| 字段 | 类型 | 语义说明 |
| --- | --- | --- |
| `sample_id` | `str` | 槽位采样唯一标识 |
| `cell_no` | `str` | 充气浮选槽编号（如 `CELL-01`） |
| `shift_batch` | `str` | 生产班次批次号（如 `SHIFT-20261211-A`） |
| `ts_ms` | `int` | 采样毫秒时间戳 |
| `collector_gpt` | `float` | 脂肪酸类捕收剂用量（g/t） |
| `pulp_ph` | `float` | 矿浆酸碱度（pH） |
| `air_lpm` | `float` | 充气器进气速率（L/min） |
| `caf2_pct` | `float` | 萤石精矿品位（%） |
| `sio2_pct` | `float` | 残余二氧化硅含量（%） |
| `caco3_pct` | `float` | 残余碳酸钙含量（%） |
| `is_padding` | `bool` | 是否为微批尾部填充槽位 |
| `tube_blocked` | `bool` | 取样管堵塞标记 |

### 1.2 药剂规则版本 (`ReagentRuleVersion`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `version_id` | `str` | 规则版本唯一标识 |
| `collector_base` | `float` | 捕收剂基准设定值（g/t） |
| `ph_target` | `float` | 矿浆目标 pH |
| `air_base` | `float` | 基准充气量（L/min） |
| `clip_norm` | `float` | 全局 L2 梯度裁剪上限（必须 `> 0`） |
| `decay_rate` | `float` | 矿石品位衰减系数（必须 `>= 0`） |
| `lr_init` | `float` | 初始步长学习率（必须 `> 0`） |
| `status` | `str` | `active` / `superseded` / `rolled_back` |

### 1.3 精矿梯度检查点 (`ConcentrateCheckpoint`)
- `weights`：8 维浮点元组，前 4 维对应 SiO2 残量预测参数，后 4 维对应 CaCO3 残量预测参数。
- `revision`：单调递增整型乐观锁版本号，初始为 `0`，每次提交原子加 `1`。
- `digest`：基于 `(shift_batch, version_id, step_count, weights)` 计算的 SHA-256 摘要。

## 2. 确定性归约与步进规范

1. **特征对齐**：输入特征向量 `x = [collector_gpt - collector_base, pulp_ph - ph_target, air_lpm - air_base, caf2_pct - 95.0]` 经过偏移稳定统计缩放并限幅至 `[-8.0, 8.0]`，零方差特征置 `0.0`。
2. **残量梯度定义**：对每个有效样本，令预测残量 `pred_sio2 = dot(w[0:4], x)`、`pred_caco3 = dot(w[4:8], x)`，误差 `err_sio2 = pred_sio2 - sio2_pct`、`err_caco3 = pred_caco3 - caco3_pct`，单样本 8 维梯度为 `[err_sio2 * x_j, err_caco3 * x_j]`，平方残量损失为 `0.5 * (err_sio2^2 + err_caco3^2)`。
3. **定标整数累加**：将单样本梯度和损失乘以定标因子 `10^12` 并采用精确十进制半偶舍入为任意精度整型，跨槽位和跨微批仅累加整型总和与有效计数 `valid_count`。
4. **步进更新**：有效样本数 `valid_count == 0` 时不修改权重且步数不变；否则求得平均梯度 `g`，以 `math.hypot(*g)` 计算 L2 范数并在超出 `clip_norm` 时等比缩放，按 `lr = max(1e-6, lr_init / (1.0 + decay_rate * step_count))` 执行 `w_new = w - lr * g_clipped`。

## 3. 持久化与并发规范

- SQLite 磁盘库默认开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA synchronous=NORMAL`；测试环境支持 `:memory:` 独立实例。
- 幂等批次提交：相同 `batch_key` 与相同 `digest` 重复提交时返回既有记录且不重复推进检查点；相同 `batch_key` 但摘要不同时抛出 `BatchDigestConflictError`。
- 乐观锁冲突：当写入检查点时 `expected_revision != db.revision`，抛出 `RevisionConflictError`。
- 迟到批次撤回：标记 `committed_batches.retracted = 1`，将对应检查点回退至撤回前安全快照并递增修订号，后续同一 `batch_key` 不可再次生效。

## 4. 命令行与 HTTP 接口规范

### CLI 子命令
- `python3 -m fluorite_col.cli demo`：输出包含 `active_version`、`batch_drift`、`quarantine_count`、`reconcile_digest`、`checkpoint_revision` 的 JSON。
- `python3 -m fluorite_col.cli bench --items 1000 --batch-size 32`：输出 `items`、`batch_size`、`elapsed_ms`、`items_per_sec`、`p95_latency_ms`、`peak_memory_kb`、`linear_ratio`。
- `python3 -m fluorite_col.cli fault-replay`：输出五态等价最大偏差 `max_abs_delta`（预期 `0.0`）以及版本切换脏批拦截状态 `stale_batch_rejected: true`。
- `python3 -m fluorite_col.cli serve --host 0.0.0.0 --port 18615`：启动多线程 HTTP 服务。

### HTTP 端点
- `GET /healthz` -> `200 OK`
- `GET /routes` -> `200 OK`
- `POST /api/cells/batches` -> `200 OK` / `400 Bad Request` / `409 Conflict`
- `GET /api/cells/checkpoints?shift_batch=...` -> `200 OK` / `404 Not Found`
- `POST /api/cells/versions/rollback` -> `200 OK` / `404 Not Found`
- `POST /api/cells/reconcile` -> `200 OK`

## 5. 二期演进兼容性约定

后续新增工艺特征维度（如抑硅剂水玻璃用量）或标样漂移修正表时，将通过递增规则版本号（如 `rule-v2`）实现平滑过渡，确保历史版本检查点与对账指纹完全可追溯。
