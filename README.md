# knowledge-base-smart-assistant

为多租户 PaaS 平台 `app.xxx` 提供智能支持的子应用（`support-assistant.app.xxx`）。

- 设计与技术方案：[docs/README.md](docs/README.md)
- 汇报版（单文件 HTML）：[docs/architecture-report/architecture-report.html](docs/architecture-report/architecture-report.html)
- 回归测试数据：[testdata/README.md](testdata/README.md)

```bash
python testdata/tools/check_fixtures.py    # 测试数据自洽校验，退出码 0 为健康
```

两个已确认的关键前提：历史工单**可读**（黄金集从真实工单构造），网关是否提供 `/embeddings` 与 rerank **未确认但不阻塞**（改为运行期能力探测 + 重排三档兜底，见 [docs/10](docs/10-model-capability-layer.md)）。
