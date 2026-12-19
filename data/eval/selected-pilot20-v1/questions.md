# 新论文试验题集：20题（v1草案）

仅含题目，不含答案。18题可回答、2题拒答候选；待人工审核。

## A1 · fundamentals

在量子电路学习（QCL）的量子—经典混合训练中，量子电路和经典计算机分别承担什么任务？

## A2 · fundamentals

层次化量子分类器论文中，qubit encoding 与 amplitude encoding 在数据编码方式上有何区别？

## A3 · fundamentals

Cong等人提出的QCNN中，池化如何利用测量结果？论文将非线性的来源归结为什么？

## A4 · fundamentals

无线传感网络的簇首选举为什么需要自适应调整重聚类频率，而不总是使用固定频率？

## B1 · single_paper

[Quantum convolutional neural networks]主要演示了哪两类量子任务？N量子比特输入对应的可变参数规模如何增长？

## B2 · single_paper

[Hierarchical quantum classifiers]使用了哪两个经典数据集和哪类量子数据？真实量子计算机上的部署使用什么数据集和设备？

## B3 · single_paper

[Circuit-centric quantum classifiers]重点采用哪一种输入编码？使用n个量子比特时，文中给出的特征向量维数上限是什么？

## B4 · single_paper

[Absence of Barren Plateaus in Quantum Convolutional Neural Networks]关于QCNN梯度方差随规模变化得出了什么结论？该结论针对哪类初始化？

## B5 · single_paper

[LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability]列出了哪些真实物理污染物？污染严重程度分为哪三级？

## B6 · single_paper

[001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub]收集了多少份错误报告，来自哪些平台及GitHub仓库？最终归纳了多少条主要发现和启示？

## B7 · single_paper

[024_Robust Reinforcement Learning via Progressive Task Sequence]将鲁棒强化学习表述成哪种优化问题？DRRL如何为当前策略组织训练任务？

## B8 · single_paper

[Visual explanations from spiking neural networks using inter-spike intervals]中的SAM输出什么形式的解释？利用什么脉冲特征，是否需要梯度或ground truth？

## C1 · cross_paper

比较[Quantum circuit learning]与[Quantum convolutional neural networks]：前者如何把输入数据送入量子电路，后者直接假设的电路输入是什么？

## C2 · cross_paper

比较[Hierarchical quantum classifiers]与[Circuit-centric quantum classifiers]在输入编码上的选择：前者对经典数据采用什么操作，后者重点研究哪种编码及其维数容量？

## C3 · cross_paper

比较[001_Investigating the bugs in reinforcement learning programs Insights from Stack Overflow and GitHub]和[024_Robust Reinforcement Learning via Progressive Task Sequence]的研究方法：哪篇分析真实错误报告，哪篇提出训练框架？各自主要产出是什么？

## D1 · implementation

[Quantum circuit learning]概述的算法中，输入编码之后、性能评估之前依次有哪些主要步骤？评估数据与训练数据是什么关系？

## D2 · implementation

[LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability]数据采集使用的主LiDAR型号、通道数、标称量程、水平视场和帧率分别是什么？

## D3 · implementation

[Hierarchical quantum classifiers]如何利用预训练来初始化1D MERA？文中报告这种做法对收敛训练步数和模型准确率有什么影响？

## E1 · unanswerable

只依据当前论文库，[LIDAROC_Realistic_LiDAR_Cover_Contamination_Dataset_for_Enhancing_Autonomous_Vehicle_Perception_Reliability]是否报告了咖啡（coffee）污染LiDAR外罩时，低、中、高三个等级分别对应的目标检测mAP？若有请给出三个数值。

## E2 · unanswerable

只依据当前论文库，[Quantum circuit learning]是否报告了使用8张NVIDIA A100 GPU训练该模型的总耗时（秒）及峰值显存（GB）？若有请给出两个准确数值。
