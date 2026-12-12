> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 萤石浮选充气槽反浮选硅钙残量微批梯度累积与数值对齐 (`fluorite_col`)

面向萤石（CaF2）反浮选充气柱群的在线矿浆监测与残余脉石（SiO2、CaCO3）梯度模型对齐系统。系统采用纯 Python 3.11 标准库实现，覆盖多槽矿浆分片接入、药剂与矿浆特征防抵消缩放、定标整数确定性跨槽归约、微批梯度步进累积与范数裁剪、异常泥化槽降权隔离与迟到 XRF 化验撤回、SQLite WAL 版本化检查点存储以及批前后对账验证。

## 本地快速运行与测试

无需安装任何第三方依赖，直接使用 Python 3.11+ 运行全量单元测试与命令行验证：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

执行完整业务演示、吞吐基准测试与多态数值等价回放：

```bash
PYTHONPATH=src python3 -m fluorite_col.cli demo
PYTHONPATH=src python3 -m fluorite_col.cli bench --items 1000 --batch-size 32
PYTHONPATH=src python3 -m fluorite_col.cli fault-replay
```

启动本地 HTTP 服务（默认监听 `0.0.0.0:18615`）：

```bash
PYTHONPATH=src python3 -m fluorite_col.cli serve --host 127.0.0.1 --port 18615
```

## 系统架构与模块边界

源码位于 `src/fluorite_col/`，按单向有向无环依赖划分为 7 个独立子包与统一入口层：

| 子包 | 核心职责 | 对外接口 |
| --- | --- | --- |
| `pulp_sharding` | 充气槽多矿浆分片接入、空取样管/填充位掩码与班次时段边界划分 | `contracts`, `service` |
| `reagent_align` | 捕收剂用量/矿浆 pH/充气量偏移稳定缩放、堵塞哨兵隔离与零方差保护 | `contracts`, `service` |
| `froth_reducer` | 规范槽位样本键排序与定标整数精确归约，确保五种执行形态数值一致 | `contracts`, `service` |
| `air_accumulator` | 微批梯度步进累积、全局 L2 范数裁剪与矿石品位衰减学习率调度 | `contracts`, `service` |
| `silica_gate` | 硅钙残量批间漂移裁决、泥化异常槽降权隔离、迟到化验撤回与版本回滚守护 | `contracts`, `service` |
| `concentrate_db` | SQLite WAL 药剂规则版本管理、精矿检查点乐观锁与幂等批次提交 | `contracts`, `service` |
| `ore_reconcile` | 批前后检查点对账摘要、五态等价对拍验证与线性复杂度吞吐基准 | `contracts`, `service` |

所有跨子包调用仅通过 `contracts` 与 `service` 公开外观层完成，各子包内部数值核心文件不对外暴露。详见 [设计文档](docs/DESIGN.md) 与 [技术规范](docs/SPEC.md)。

## HTTP 接口一览

服务提供以下 JSON 接口：

- `GET /healthz`：健康检查与当前激活药剂规则版本。
- `GET /routes`：已注册路由表与方法清单。
- `POST /api/cells/batches`：提交浮选槽矿浆微批样本，执行对齐、归约、漂移校验与检查点推进。
- `GET /api/cells/checkpoints`：按班次查询精矿梯度检查点、版本号与乐观锁修订号。
- `POST /api/cells/versions/rollback`：原子回滚药剂规则版本并隔离旧版本在途状态。
- `POST /api/cells/reconcile`：生成批前后对账摘要与五态数值一致性校验报告。

## 数值对齐保证与边界处理

- **严格半开班次窗口**：仅接纳 `[window_start_ms, window_end_ms)` 内的有效采样，窗口右端点归属下一班次，防止跨班边界重复计入。
- **堵塞哨兵与填充零贡献**：浓度计堵塞值（`<= -900` 或 `>= 9999`）、非有限浮点及空取样管标记均在统计前隔离，不参与均值方差估计，对梯度和有效样本计数严格贡献 `0`。
- **五态归约一致**：逐条、微批、全批、乱序以及带填充的多分片执行路径先映射至 `10^12` 精度定标整数累加，仅在最终聚合阶段做一次有效计数归一化，消除浮点结合律差异与不等长分片均值偏差。
- **版本隔离与并发控制**：检查点更新受乐观锁 `revision` 约束，批次提交按 `batch_key` 与摘要保证幂等；药剂版本回滚后，旧版本滞留分片会被显式拒绝。

## 可选容器化部署

如需在容器环境中启动服务，可使用根目录下的 `Dockerfile` 与 `docker-compose.yml`：

```bash
docker compose up -d --build
docker compose down --remove-orphans
```
