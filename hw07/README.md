\# 胸部X光肺炎检测实验（hw07）



\## 1. 项目简介

本项目基于Kaggle公开数据集`Chest X-Ray Images (Pneumonia)`，使用PyTorch实现了基于ResNet50迁移学习的肺炎二分类模型，完成了从数据准备、模型训练到评估分析的完整流程。



\## 2. 运行环境

\- Python 3.8+

\- 依赖包见`requirements.txt`

\- 推荐在Kaggle Notebook运行（自带GPU与数据集）



\## 3. 运行步骤

1\. 在Kaggle新建Notebook，挂载数据集：`Chest X-Ray Images (Pneumonia)`

2\. 将`train.ipynb`代码复制到Notebook中运行

3\. 训练完成后，结果图片将保存在`figures/`目录



\## 4. 实验结果摘要

\- 测试集Accuracy: \~93%

\- 测试集Precision: \~92%

\- 测试集Recall: \~98%

\- 测试集F1 Score: \~95%



\## 5. 数据集说明

使用Kaggle公开数据集，共5800余张儿童胸部X光片，包含`NORMAL`和`PNEUMONIA`两类。忽略原始val集，从train中按8:2重新划分训练/验证集。

