# 论文库 60 题盲测

默认从项目工作树运行。评测结果保存在 reports/lidar-blind60，原始 PDF、数据库、API Key、临时账号与推理缓存不属于可分发材料。对外分享前检查原始输出是否包含未授权的原文或个人信息。

## 离线核对

保留目录结构，在项目环境下运行以下两条命令即可验证输入、原始试次和评分的哈希，并从已经保存的判分和实测回答生成对照结果。无需登录模型平台。

```sh
.venv/bin/python scripts/blind60/analyze.py
.venv/bin/python scripts/blind60/report.py
```

- data/eval/lidar-blind60 保存原始清单、预注册方案、题目和评分依据，questions.py 用于首轮编题。冻结后不重新生成题目。
- files_a.py 继承上轮的文件工具。platform_b.py、config_b.py、ingest_check.py 和 native_search.py 仅用于本机临时 WeKnora 实例。部署时使用单独随机密码、一次性数据库和本机回环端口，禁止将它们指向已有环境。容器与临时凭据不随报告提供。
- run.py 读取冻结问题和当前索引，按预注册调度四组。分析程序从回答还原盲审 ID，不需要系统和答卷的临时映射文件。
- blind.py 去除系统、轮次、工具轨迹，统一引用卡片。judge.py 仅处理匿名包，模型评审会产生费用。review.py 提示需核对的等价页和评分分歧，adjudicate.py 记录本轮个案复核。个案覆盖基于盲审 ID，只适用于已封存的答卷。
- budget.py、supplement_review.py、add_finalize.py 仅用于主实验后的 B 组预算检查。与主实验的原文和评分分开保存。
- 结果文件包括主试验 raw/轮次/分组/题号.json 和补测 supplement/轮次/题号.json。trials.csv 的 review 列对应盲审 ID，path 列对应相对于报告目录的原始输出。summary.json 中的 matched 和 both_valid 是辅助字段，表示同一题同一轮双方正常给出文本时的共同试次数与通过数，不用作主分母。

## 数据边界

已有评测题已公开，不能用于下一轮独立盲测。如果据此修复代码，下一次先做固定题回归，再用新文献或新考点测泛化。不要覆盖本轮原始回答或签名。
