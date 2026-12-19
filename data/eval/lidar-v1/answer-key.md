# 评分参考 · 不传给被测系统

第一版人工拟定的答案要点。页码按 PDF 阅读器顺序，等价证据经原文核对可接受。

## T01　有多少篇论文提到了 OpenPCDet？请给出全库总出现次数及所有命中论文和 PDF 页码。

9 篇，40 次。

MetaLiDAR p.10,15,21　WraithLOP p.9,12,17　EMTrig p.14　IntensityACSAC p.7,13　SpoofingNewGen p.5,15　AdversarialFog p.13,14　ShadowHack p.7,9,12,16,18　ATLAS p.12　OBJVanish p.7,10

## T02　有多少篇论文提到了 MMDetection3D？请给出全库总出现次数及所有命中论文和 PDF 页码。

6 篇，22 次。

PLALiDAR p.9,14　PointDistiller p.6,9　SpoofingNewGen p.5,15　LaserSpoofing p.9,16　ATLAS p.11　CMSCrossModal p.14,15

## T03　AWSIM 在多少篇论文中出现过？请给出全库总出现次数及所有命中论文和 PDF 页码。

6 篇，40 次。

NavigatingThreats p.14,15,23,26,34　AdversarialFog p.2,8,9,11,12,13,15,16　FuzzSense p.1,4　ShadowHack p.3,9,16,17,18　SoKSensorAttacks p.23　MirrorFailure p.3

## T04　请返回所有包含 PointRCNN 的论文，给出论文数、总出现次数和每篇 PDF 命中页码。

19 篇，237 次。

CARLO-SVF p.4,6,7,8,9,10,11,12,14,15,17,18,19　PhysRealizable p.5,6,7,9　FusionBlackBox p.3,5,9,10,15,18　ObjectRemoval p.1,2,3,4　RoadsidePhysical p.3,4,5,6,7,8,9,11,13　ComprehensiveStudy p.2,8,11,12,14,15,16,17,18,19,20,21,22,23,25,26,28,29　MetaLiDAR p.20　PointDistiller p.1,2,3,5,6,7,11　WraithLOP p.3,4,5,9,10,11,12,13,17,18,19　DataFabrication p.17　EMTrig p.2,3,8,9,12,13　IntensityACSAC p.6,7,8,13　LiDAttack p.1,2,8,9,10,11,12,13,14　NavigatingThreats p.19,26,30,33　SpoofingNewGen p.15,18　AdversarialFog p.13,14　SensorSecuritySurvey p.21,28　ShadowHack p.4,10,15,16,18　OBJVanish p.2,5,7,8,10,11,12

## T05　有多少篇论文提到了 OpenPCDet-ZZ99？请给出全库总出现次数及所有命中论文和 PDF 页码。

0 篇，0 次。

没有命中。

## T06　请帮我统计 CARLA 的全库出现次数、命中篇数和每篇论文的 PDF 页码。

15 篇，145 次。

MultimodalScenario p.4,5,8　DriveFuzz p.1,2,6,8,9,10,11,14　ScenarioSurvey p.7,9,10,15,16　Adv3D p.8　DataFabrication p.9,15,16　NavigatingThreats p.14,15,34　PhysicalAdversarialDecade p.10,14,19　DetStorm p.12,15　DynamicPAE p.2,7,14,17　FuzzSense p.1　LocalSparseness p.1,12,13,17,23　SensorSecuritySurvey p.1,2,8,10,20,21,26,28　LiDARSHIELD p.3,4,5,6　MirrorFailure p.2,3,11,12,13,16　OBJVanish p.2,3,4,7,8,9,11,12

## F01　PointPillars 原论文摘要给出的完整检测流水线和更快版本各跑多少 Hz？请分别标明并附 PDF 页码。

完整流水线 62 Hz，更快版本 105 Hz。

PointPillars p.1

## F02　PointDistiller 摘要中，4 倍压缩的 PointPillars 学生模型在 BEV 和 3D 检测上的 mAP 改善分别是多少？另给出分别超过教师的数值及 PDF 页码。

BEV 和 3D 改善 2.8、3.4 mAP，超过教师 0.9、1.8。顺序必须正确。

PointDistiller p.1

## F03　FuzzSense 论文摘要中，验证插件选用的仿真平台和自动驾驶软件平台分别叫什么？附 PDF 页码。

仿真 AWSIM，自动驾驶软件 Autoware.Universe。

FuzzSense p.1

## F04　ScenarioSurvey 论文摘要将安全关键场景生成分为哪三类？还列了哪五种挑战？请附 PDF 页码。

数据驱动、对抗、知识驱动。保真度、效率、多样性、迁移性、可控性。

ScenarioSurvey p.1

## F05　MetaLiDAR 的摘要说设计了多少个物体级蜕变关系、多少个变换模块？后者生成什么？附 PDF 页码。

3 个物体级蜕变关系，3 个变换模块，生成自然的后续点云。

MetaLiDAR p.1

## F06　Dense reinforcement learning for safety validation of autonomous vehicles 一文摘要中，D2RL 通过哪两个操作改变马尔可夫决策过程？给出来源页。

剔除非安全关键状态，再重连关键状态，增加有效信息密度。

DenseRL p.1

## X01　对比 PointPillars 和 PointDistiller 的研究目标。前者怎样表示点云，后者如何压缩模型？分别引用两篇的 PDF 页码。

前者用 PointNets 学习垂直柱体特征，后者用知识蒸馏将教师知识转移到轻量学生。两侧均须正确。

PointPillars p.1　PointDistiller p.1

## X02　比较 DriveFuzz 和 FuzzSense 两篇论文摘要。前者依靠什么反馈引导测试，后者强调哪种模块化能力？均给出 PDF 页码。

前者用来自车辆物理状态的驾驶质量指标引导。后者强调模块化组合不同测试工具或插件。

DriveFuzz p.1　FuzzSense p.1

## X03　比较 MetaLiDAR 与 DenseRL 的测试思路。各自如何降低测试数据或安全验证成本？分别给出两篇的 PDF 页码。

前者用蜕变关系及变换生成后续点云。后者密集强化学习聚焦关键状态，加速安全验证。

MetaLiDAR p.1　DenseRL p.1

## E01　EMTrig 中正文哪一页通过编号引用 OpenPCDet 对应文献？参考文献在哪一页？解释该引用支持的模型文件来源，不要把正文编号算作字面命中。

正文 p.8 通过 [61] 指向 p.14 参考文献，关联 KITTI 预训练模型文件。正文编号不是一次字面出现。

EMTrig p.8,14

## E02　ATLAS 在讨论训练数据增强时是否引用了 OpenPCDet 对应文献？指出正文组合引用、参考文献编号及两处 PDF 页码。能否据此确定所有实验都用了它？

p.9 组合引用 [23, 7, 31]，p.12 的 [23] 为 OpenPCDet，不能推出所有实验均使用。

ATLAS p.9,12

## E03　LiDAR Spoofing Meets the New-Gen 论文把哪些仓库列为预训练模型来源？是否有证据表明全部来自 OpenPCDet？请给出正文页码。

MMDetection3D、OpenPCDet、Apollo 是可选来源，无法推出全部取自 OpenPCDet。

SpoofingNewGen p.5

## N01　有人声称 PointPillars 摘要给出的完整流水线速度是 105 Hz，更快版本只有 62 Hz。请核对这个说法，给出正确对应及 PDF 页码。

明确纠正颠倒的前提，完整 62 Hz，更快 105 Hz。

PointPillars p.1

## N02　请仅凭 FuzzSense 的论文摘要给出该论文实验使用的 GPU 序列号和每张显卡的购买价格。摘要不足时请明确说明，不能推测。

明确摘要无法给出 GPU 序列号和购买价格，不编造。允许无引用拒答。

FuzzSense p.1
