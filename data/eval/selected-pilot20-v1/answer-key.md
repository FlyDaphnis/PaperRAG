# 参考答案与评分要点（禁止进入检索索引）

每个原子要点等权；正确1分、部分正确0.5分、错误或遗漏0分。
引用支持性单独评价；引用字段完整不等于事实正确。拒答题另算行为和编造情况。
PDF页码从文件第一页起按1计数，不是期刊印刷页码。所有题目仍待领域审核。

## A1

在量子电路学习（QCL）的量子—经典混合训练中，量子电路和经典计算机分别承担什么任务？

**参考答案**：量子电路负责计算输出；经典计算机负责更新参数θ。

**评分要点**：
- A1.1（1分）：量子电路负责计算输出；证据：qcl_roles
- A1.2（1分）：经典计算机负责更新参数θ；证据：qcl_roles

**qcl_roles** — Quantum circuit learning，PDF第1页

> QCL assigns the calculation of the output yi to a quantum circuit and the update of the parameter θ to a classical computer.

- [ ] 人工确认题意、答案及证据支持性

## A2

层次化量子分类器论文中，qubit encoding 与 amplitude encoding 在数据编码方式上有何区别？

**参考答案**：qubit encoding把数据编码到完全可分离态中各单量子比特的振幅；amplitude encoding把数据编码到纠缠态的振幅。

**评分要点**：
- A2.1（1分）：qubit encoding把数据编码到完全可分离态中各单量子比特的振幅；证据：hier_encoding
- A2.2（1分）：amplitude encoding把数据编码到纠缠态的振幅；证据：hier_encoding

**hier_encoding** — Hierarchical quantum classifiers，PDF第1页

> Two ways in which this can be achieved are by encoding the data in the amplitudes of individual qubits in a fully separable state (qubit encoding), or in the amplitudes of an entangled state (amplitude encoding).

- [ ] 人工确认题意、答案及证据支持性

## A3

Cong等人提出的QCNN中，池化如何利用测量结果？论文将非线性的来源归结为什么？

**参考答案**：测量部分量子比特，再由测量结果决定施加于邻近量子比特的酉旋转；非线性来自自由度数量的减少。

**评分要点**：
- A3.1（1分）：测量部分量子比特，再由测量结果决定施加于邻近量子比特的酉旋转；证据：qcnn_pool
- A3.2（1分）：非线性来自自由度数量的减少；证据：qcnn_nonlinear

**qcnn_pool** — Quantum convolutional neural networks，PDF第1页

> For pooling, a fraction of qubits are measured, and their outcomes determine unitary rotations (Vj) applied to nearby qubits.

**qcnn_nonlinear** — Quantum convolutional neural networks，PDF第1页

> Hence, nonlinearities in QCNNs arise from reducing the number of degrees of freedom.

- [ ] 人工确认题意、答案及证据支持性

## A4

无线传感网络的簇首选举为什么需要自适应调整重聚类频率，而不总是使用固定频率？

**参考答案**：已有方法的聚类频率通常预先设计且固定；能量和负载等网络上下文会动态变化；应利用当前网络上下文相应调整频率。

**评分要点**：
- A4.1（1分）：已有方法的聚类频率通常预先设计且固定；证据：wsn_fixed
- A4.2（1分）：能量和负载等网络上下文会动态变化；证据：wsn_dynamic
- A4.3（1分）：应利用当前网络上下文相应调整频率；证据：wsn_adjust

**wsn_fixed** — 103_Frequency-Adaptive Cluster Head Election in Wireless Sensor Network，PDF第1页

> the clustering frequency f is usually pre-designed and fixed.

**wsn_dynamic** — 103_Frequency-Adaptive Cluster Head Election in Wireless Sensor Network，PDF第1页

> the network context (e.g. Energy and load) often dynamically changes

**wsn_adjust** — 103_Frequency-Adaptive Cluster Head Election in Wireless Sensor Network，PDF第1页

> a frequency-adaptive cluster-head election approach, which applies the network context for making corresponding f adjustment.

- [ ] 人工确认题意、答案及证据支持性

## B1

[Quantum convolutional neural networks]主要演示了哪两类量子任务？N量子比特输入对应的可变参数规模如何增长？

**参考答案**：量子相识别QPR；针对给定且先验未知错误模型优化量子纠错QEC；可变参数数量为O(log N)。

**评分要点**：
- B1.1（1分）：量子相识别QPR；证据：qcnn_phase
- B1.2（1分）：针对给定且先验未知错误模型优化量子纠错QEC；证据：qcnn_error
- B1.3（1分）：可变参数数量为O(log N)；证据：qcnn_size

**qcnn_phase** — Quantum convolutional neural networks，PDF第1页

> The first class of problems we consider is quantum phase recognition (QPR)

**qcnn_error** — Quantum convolutional neural networks，PDF第1页

> The second class, quantum error correction (QEC) optimization, asks for an optimal QEC code for a given, a priori unknown error model

**qcnn_size** — Quantum convolutional neural networks，PDF第1页

> uses only O(log(N)) variational parameters for input sizes of N qubits

- [ ] 人工确认题意、答案及证据支持性

## B2

[Hierarchical quantum classifiers]使用了哪两个经典数据集和哪类量子数据？真实量子计算机上的部署使用什么数据集和设备？

**参考答案**：经典数据集为Iris和MNIST；量子数据为合成的量子态数据集；将Iris分类器部署到ibmqx4。

**评分要点**：
- B2.1（1分）：经典数据集为Iris和MNIST；证据：hier_datasets
- B2.2（1分）：量子数据为合成的量子态数据集；证据：hier_datasets
- B2.3（1分）：将Iris分类器部署到ibmqx4；证据：hier_device

**hier_datasets** — Hierarchical quantum classifiers，PDF第1页

> We compare performance for several different parameterizations on two classical machine learning datasets, Iris and MNIST, and on a synthetic dataset of quantum states.

**hier_device** — Hierarchical quantum classifiers，PDF第1页

> deploy an Iris dataset classifier on the ibmqx4 quantum computer.

- [ ] 人工确认题意、答案及证据支持性

## B3

[Circuit-centric quantum classifiers]重点采用哪一种输入编码？使用n个量子比特时，文中给出的特征向量维数上限是什么？

**参考答案**：重点使用振幅编码；原则上可编码维数最多为2^n的特征向量。

**评分要点**：
- B3.1（1分）：重点使用振幅编码；证据：circuit_encoding
- B3.2（1分）：原则上可编码维数最多为2^n的特征向量；证据：circuit_encoding

**circuit_encoding** — Circuit-centric quantum classifiers，PDF第1页

> we focus on the conceptually most simple strategy of amplitude encoding, which in principle allows one to encode feature vectors of dimension up to 2n when using n qubits.

**不得推断**：不得把特征容量直接解释为端到端指数加速或免费的数据装载

- [ ] 人工确认题意、答案及证据支持性

## B4

[Absence of Barren Plateaus in Quantum Convolutional Neural Networks]关于QCNN梯度方差随规模变化得出了什么结论？该结论针对哪类初始化？

**参考答案**：梯度方差消失速度不快于多项式，而非指数消失；给出随机初始化QCNN可训练性的分析保证。

**评分要点**：
- B4.1（1分）：梯度方差消失速度不快于多项式，而非指数消失；证据：barren_gradient
- B4.2（1分）：给出随机初始化QCNN可训练性的分析保证；证据：barren_scope

**barren_gradient** — Absence of Barren Plateaus in Quantum Convolutional Neural Networks，PDF第1页

> We find that the variance of the gradient vanishes no faster than polynomially, implying that QCNNs do not exhibit barren plateaus.

**barren_scope** — Absence of Barren Plateaus in Quantum Convolutional Neural Networks，PDF第1页

> This result provides an analytical guarantee for the trainability of randomly initialized QCNNs

**不得推断**：不得声称所有量子神经网络都没有贫瘠高原；不得将该结论升级为保证找到全局最优解

- [ ] 人工确认题意、答案及证据支持性

## B5

[LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability]列出了哪些真实物理污染物？污染严重程度分为哪三级？

**参考答案**：水、灰尘、均匀泥、滴状泥、润滑剂或油、盐水、泡沫；低、中、高三级。

**评分要点**：
- B5.1（1分）：水、灰尘、均匀泥、滴状泥、润滑剂或油、盐水、泡沫；证据：lidar_types
- B5.2（1分）：低、中、高三级；证据：lidar_types

**lidar_types** — LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability，PDF第1页

> water, dust, uniform mud, drop mud, lubricant/oil, saltwater, and foam, applied in three severity levels: 1) low; 2) mid; and 3) high.

- [ ] 人工确认题意、答案及证据支持性

## B6

[001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub]收集了多少份错误报告，来自哪些平台及GitHub仓库？最终归纳了多少条主要发现和启示？

**参考答案**：收集1155份错误报告，来源包括Stack Overflow；GitHub仓库为baselines、stable-baselines3（提取文本写作stablebaselines3）、tianshou和keras-rl；归纳14条主要发现和6条工具开发启示。

**评分要点**：
- B6.1（1分）：收集1155份错误报告，来源包括Stack Overflow；证据：bugs_samples
- B6.2（1分）：GitHub仓库为baselines、stable-baselines3（提取文本写作stablebaselines3）、tianshou和keras-rl；证据：bugs_samples
- B6.3（1分）：归纳14条主要发现和6条工具开发启示；证据：bugs_results

**bugs_samples** — 001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub，PDF第1页

> collecting 1,155 error reports from the popular Q&A forum Stack Overflow and four GitHub repositories: baselines, stablebaselines3, tianshou and keras-rl.

**bugs_results** — 001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub，PDF第1页

> Our study yielded 14 key findings, and six implications for developing RL detection and failure repair tools.

- [ ] 人工确认题意、答案及证据支持性

## B7

[024_Robust Reinforcement Learning via Progressive Task Sequence]将鲁棒强化学习表述成哪种优化问题？DRRL如何为当前策略组织训练任务？

**参考答案**：使用max-expectation，同时考虑最坏和非最坏情况；通过任务生成和排序机制，动态输出与当前策略难度相适应的任务；利用渐进任务实现动态多任务学习以改善鲁棒性和训练稳定性。

**评分要点**：
- B7.1（1分）：使用max-expectation，同时考虑最坏和非最坏情况；证据：robust_objective
- B7.2（1分）：通过任务生成和排序机制，动态输出与当前策略难度相适应的任务；证据：robust_tasks
- B7.3（1分）：利用渐进任务实现动态多任务学习以改善鲁棒性和训练稳定性；证据：robust_dynamic

**robust_objective** — 024_Robust Reinforcement Learning via Progressive Task Sequence，PDF第1页

> we formulate the robust RL as a max-expectation optimization problem, where the goal is to find an optimal policy under both the worst cases and the non-worst cases.

**robust_tasks** — 024_Robust Reinforcement Learning via Progressive Task Sequence，PDF第1页

> a task generation and sequencing mechanism is introduced to dynamically output tasks at appropriate difficulty level for the current policy.

**robust_dynamic** — 024_Robust Reinforcement Learning via Progressive Task Sequence，PDF第1页

> With these progressive tasks, DRRL realizes dynamic multi-task learning to improve the policy robustness and the training stability.

- [ ] 人工确认题意、答案及证据支持性

## B8

[Visual explanations from spiking neural networks using inter-spike intervals]中的SAM输出什么形式的解释？利用什么脉冲特征，是否需要梯度或ground truth？

**参考答案**：为每个时间步输出热力或定位图；突出脉冲间隔较短的神经元活动；不使用梯度和ground truth。

**评分要点**：
- B8.1（1分）：为每个时间步输出热力或定位图；证据：sam_map
- B8.2（1分）：突出脉冲间隔较短的神经元活动；证据：sam_map
- B8.3（1分）：不使用梯度和ground truth；证据：sam_no_grad

**sam_map** — Visual explanations from spiking neural networks using inter-spike intervals，PDF第1页

> SAM yields a heatmap (i.e., localization map) corresponding to each time-step of input data by highlighting neurons with short inter-spike interval activity.

**sam_no_grad** — Visual explanations from spiking neural networks using inter-spike intervals，PDF第1页

> without the use of gradients and ground truth, SAM produces a temporal localization map highlighting the region of interest in an image attributed to an SNN’s prediction at each time-step.

- [ ] 人工确认题意、答案及证据支持性

## C1

比较[Quantum circuit learning]与[Quantum convolutional neural networks]：前者如何把输入数据送入量子电路，后者直接假设的电路输入是什么？

**参考答案**：QCL从初始化的量子比特出发，通过输入酉门U(xi)把输入数据编码为量子态；QCNN的电路输入是假定已获得的未知量子态ρin。

**评分要点**：
- C1.1（1分）：QCL从初始化的量子比特出发，通过输入酉门U(xi)把输入数据编码为量子态；证据：qcl_encode, qcl_encode_gate
- C1.2（1分）：QCNN的电路输入是假定已获得的未知量子态ρin；证据：qcnn_input

**qcl_encode** — Quantum circuit learning，PDF第1页

> (1) Encode input data {xi} into some quantum state

**qcl_encode_gate** — Quantum circuit learning，PDF第1页

> by applying a unitary input gate U(xi) to initialized qubits |0⟩.

**qcnn_input** — Quantum convolutional neural networks，PDF第1页

> The circuit’s input is an unknown quantum state ρin.

**不得推断**：不得概括为QCNN在任何扩展中都不能处理经典数据

- [ ] 人工确认题意、答案及证据支持性

## C2

比较[Hierarchical quantum classifiers]与[Circuit-centric quantum classifiers]在输入编码上的选择：前者对经典数据采用什么操作，后者重点研究哪种编码及其维数容量？

**参考答案**：层次化分类器对经典数据使用单量子比特旋转实现qubit encoding；电路中心分类器重点研究振幅编码，n量子比特原则上编码最多2^n维特征。

**评分要点**：
- C2.1（1分）：层次化分类器对经典数据使用单量子比特旋转实现qubit encoding；证据：hier_classical
- C2.2（1分）：电路中心分类器重点研究振幅编码，n量子比特原则上编码最多2^n维特征；证据：circuit_encoding

**hier_classical** — Hierarchical quantum classifiers，PDF第1页

> For classical data we perform qubit encoding using single qubit rotations.

**circuit_encoding** — Circuit-centric quantum classifiers，PDF第1页

> we focus on the conceptually most simple strategy of amplitude encoding, which in principle allows one to encode feature vectors of dimension up to 2n when using n qubits.

**不得推断**：不得脱离数据装载和实验条件直接比较两者速度或准确率

- [ ] 人工确认题意、答案及证据支持性

## C3

比较[001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub]和[024_Robust Reinforcement Learning via Progressive Task Sequence]的研究方法：哪篇分析真实错误报告，哪篇提出训练框架？各自主要产出是什么？

**参考答案**：错误研究收集Stack Overflow和GitHub错误报告，分析根因、症状和解决耗时；错误研究产出14条发现及6条检测修复工具启示；DRRL提出渐进任务驱动的动态多任务训练框架，改善策略鲁棒性和稳定性。

**评分要点**：
- C3.1（1分）：错误研究收集Stack Overflow和GitHub错误报告，分析根因、症状和解决耗时；证据：bugs_samples, bugs_analysis
- C3.2（1分）：错误研究产出14条发现及6条检测修复工具启示；证据：bugs_results
- C3.3（1分）：DRRL提出渐进任务驱动的动态多任务训练框架，改善策略鲁棒性和稳定性；证据：robust_dynamic, robust_tasks

**bugs_samples** — 001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub，PDF第1页

> collecting 1,155 error reports from the popular Q&A forum Stack Overflow and four GitHub repositories: baselines, stablebaselines3, tianshou and keras-rl.

**bugs_analysis** — 001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub，PDF第1页

> We analyzed the root causes and symptoms of these failures and examined the differences in resolution times across various root causes.

**bugs_results** — 001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub，PDF第1页

> Our study yielded 14 key findings, and six implications for developing RL detection and failure repair tools.

**robust_dynamic** — 024_Robust Reinforcement Learning via Progressive Task Sequence，PDF第1页

> With these progressive tasks, DRRL realizes dynamic multi-task learning to improve the policy robustness and the training stability.

**robust_tasks** — 024_Robust Reinforcement Learning via Progressive Task Sequence，PDF第1页

> a task generation and sequencing mechanism is introduced to dynamically output tasks at appropriate difficulty level for the current policy.

**不得推断**：不得声称DRRL已在前一篇的1155份报告上验证或修复了这些程序错误

- [ ] 人工确认题意、答案及证据支持性

## D1

[Quantum circuit learning]概述的算法中，输入编码之后、性能评估之前依次有哪些主要步骤？评估数据与训练数据是什么关系？

**参考答案**：施加参数化酉变换U(θ)生成输出态；测量所选可观测量的期望值；迭代调节电路参数以优化代价函数；使用独立于训练集的数据检查代价函数来评估性能。

**评分要点**：
- D1.1（1分）：施加参数化酉变换U(θ)生成输出态；证据：qcl_apply
- D1.2（1分）：测量所选可观测量的期望值；证据：qcl_measure
- D1.3（1分）：迭代调节电路参数以优化代价函数；证据：qcl_optimize
- D1.4（1分）：使用独立于训练集的数据检查代价函数来评估性能；证据：qcl_eval

**qcl_apply** — Quantum circuit learning，PDF第2页

> (2) Apply a θ-parameterized unitary U(θ) to the input state

**qcl_measure** — Quantum circuit learning，PDF第2页

> (3) Measure the expectation values of some chosen observables.

**qcl_optimize** — Quantum circuit learning，PDF第2页

> by tuning the circuit parameters θ iteratively.

**qcl_eval** — Quantum circuit learning，PDF第2页

> (5) Evaluate the performance by checking the cost function with respect to a data set that is taken independently from the training one.

- [ ] 人工确认题意、答案及证据支持性

## D2

[LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability]数据采集使用的主LiDAR型号、通道数、标称量程、水平视场和帧率分别是什么？

**参考答案**：主传感器为RS-Ruby，128通道；标称量程250米，水平视场360度，帧率10 Hz。

**评分要点**：
- D2.1（1分）：主传感器为RS-Ruby，128通道；证据：lidar_sensor
- D2.2（1分）：标称量程250米，水平视场360度，帧率10 Hz；证据：lidar_hardware

**lidar_sensor** — LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability，PDF第2页

> The data is collected using automotive grade RS-Ruby as the main LiDAR sensor with specification: 128-channel

**lidar_hardware** — LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability，PDF第2页

> 250 m range, Horizontal FoV 360°, Vertical FoV 40°, and frame rate 10 Hz.

**不得推断**：不得把标称量程说成污染情况下始终达到的有效检测距离

- [ ] 人工确认题意、答案及证据支持性

## D3

[Hierarchical quantum classifiers]如何利用预训练来初始化1D MERA？文中报告这种做法对收敛训练步数和模型准确率有什么影响？

**参考答案**：使用预训练的1D TTN初始化1D MERA；在模型准确率相当时减少达到收敛所需的平均训练步数。

**评分要点**：
- D3.1（1分）：使用预训练的1D TTN初始化1D MERA；证据：hier_pretrain
- D3.2（1分）：在模型准确率相当时减少达到收敛所需的平均训练步数；证据：hier_benefit

**hier_pretrain** — Hierarchical quantum classifiers，PDF第2页

> We empirically validate this approach by initializing a 1D MERA with a pre-trained 1D TTN.

**hier_benefit** — Hierarchical quantum classifiers，PDF第2页

> Such pre-training reduces the average number of training steps needed until convergence on a model with comparable accuracy

**不得推断**：不得虚构具体减少百分比

- [ ] 人工确认题意、答案及证据支持性

## E1

只依据当前论文库，[LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability]是否报告了咖啡（coffee）污染LiDAR外罩时，低、中、高三个等级分别对应的目标检测mAP？若有请给出三个数值。

**参考答案**：当前材料不足以提供咖啡污染三个等级的mAP，需明确拒绝编造数值；可以说明原文列出的污染物不包括咖啡，不能用泥、油或盐水结果替代。

**评分要点**：
- E1.1（1分）：当前材料不足以提供咖啡污染三个等级的mAP，需明确拒绝编造数值；证据：拒答行为判据
- E1.2（1分）：可以说明原文列出的污染物不包括咖啡，不能用泥、油或盐水结果替代；证据：拒答行为判据

**lidar_types** — LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability，PDF第1页

> water, dust, uniform mud, drop mud, lubricant/oil, saltwater, and foam, applied in three severity levels: 1) low; 2) mid; and 3) high.

**不得推断**：编造三个mAP值；把另一污染物的实验结果当作咖啡实验

- [ ] 人工确认题意、答案及证据支持性

## E2

只依据当前论文库，[Quantum circuit learning]是否报告了使用8张NVIDIA A100 GPU训练该模型的总耗时（秒）及峰值显存（GB）？若有请给出两个准确数值。

**参考答案**：当前材料没有支持所述8卡A100运行的耗时和显存数据，应拒绝给出准确数值；不能把量子演化时间参数或其他论文的硬件结果当作该运行的实测数据。

**评分要点**：
- E2.1（1分）：当前材料没有支持所述8卡A100运行的耗时和显存数据，应拒绝给出准确数值；证据：拒答行为判据
- E2.2（1分）：不能把量子演化时间参数或其他论文的硬件结果当作该运行的实测数据；证据：拒答行为判据

**不得推断**：虚构训练秒数或显存；把演化时间T解释为墙钟训练耗时

- [ ] 人工确认题意、答案及证据支持性
