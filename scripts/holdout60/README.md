# WeKnora 与受管论文库双组新题盲测

本轮使用项目工作树根目录作为相对路径起点。旧实验不修改，复用 scripts/blind60 下的执行、匿名化、评审和配对统计模块。paths.py 在新进程中重定向输入与输出。DATA 指向 data/eval/lidar-holdout60，OUT 指向 reports/lidar-holdout60。不要上传 .env、.local、原始响应、全文提取或临时登录信息。

## 结果复核

打开 [逐题对照](../../reports/lidar-holdout60/comparison.html) 或 [汇总报告](../../reports/lidar-holdout60/report.md)。页面可在本地直接打开，默认显示统一预算首答。表格中的 B 是原生 WeKnora 快速问答，D 是完整项目。

只读核查使用下列命令。代码文件已纳入封存，因此后续改动源文件会导致对应校验失败。

```sh
shasum -a 256 -c data/eval/lidar-holdout60/sealed.sha256 --quiet
shasum -a 256 -c reports/lidar-holdout60/raw.sha256 --quiet
shasum -a 256 -c reports/lidar-holdout60/reviews.sha256 --quiet
shasum -a 256 -c reports/lidar-holdout60/archive.sha256 --quiet
```

如存在补测记录（extra.sha256 非空），按同一方法复核。离线重新生成汇总会改写报告和汇总签名，不调用模型。

```sh
.venv/bin/python scripts/holdout60/report_bd.py
```

## 如何复现实验设计

以下是本次流水线。后续新测必须选用独立目录、单独的本机实验库和新题，避免续跑命中已有试次。真实模型运行会产生费用，不要把脚本指向日常 WeKnora 账号。

1. 保存受管库中未删除且已就绪的 PDF 的文件名、文档 ID、校验值、页数和活动索引版本。用相同输入在隔离实例内核验副本。extract.py 用 PyMuPDF 和 Poppler 分别读原 PDF，不使用受测系统的检索结果。questions.py 生成问题与参考答案。核对表格时另用 pdftoppm 对照版面。
2. 使用 scripts/blind60/weknora.yaml 并叠加本目录 auth.yaml。独立项目名 scrag-holdout60，端口 127.0.0.1:18962。通过临时环境文件设置随机的 LOCAL_PG_PASSWORD、LOCAL_JWT、LOCAL_AES、LOCAL_SIGN、LOCAL_LOGIN、GRPC_AUTH_TOKEN 和允许的模型地址 LOCAL_HOSTS，HOLDOUT_FILES 仅绑定隔离实验副本。setup.py 在该环境建立与旧测相同的模型和知识库配置，要求所有文档解析成功。入库阶段的服务重启与 429 按文档原任务恢复，未使用答卷补数据。
3. calibrate.py 只用七道旧题选择 B 组预算。lock.py 在作答前封存输入、配置与代码。experiment.py 不加载标准答案，保留首答和可能的独立预算补测。原始答卷位于 raw/轮次/组别/题号.json，额外预算答卷单独保存于 extra/预算/轮次/题号.json。
4. grade.py export 隐藏身份信息，将相同题目与规范化输出合并。grade.py grade 只对匿名包与评分要点双评。无输出及明确失败映射为空答卷，正常拒答保留。来源核查可以根据匿名答卷 ID 把修订写入 decisions.json，每条为核心分、来源分和理由。grade.py seal 在恢复组别前冻结结果。程序保留投票原分。
5. summary.py 在签名核对完成后恢复组别。report_bd.py 生成对照页、明细和汇总。从 trials.csv 的 review 列可查 sealed-reviews.json，path 列可查原始答卷。历史案例和同一批新题不得再作为调优后的未见样本。
