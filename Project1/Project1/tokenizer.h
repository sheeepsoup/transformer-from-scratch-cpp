#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include<iostream>
#include<glm/glm/glm.hpp>
#include <random>
#include <cassert>
#define MAX_PROCESS_TOKEN_NUM 128//一次处理的最大token数量[赋位置信息的地方]
using Matrix = std::vector<std::vector<float>>;

namespace TokenizerNS
{

	class Tokenizer
	{
	public:
		//功能函数---[一般给外面用]
		Matrix Forward(std::string text);//前向传播函数[输入字符串，输出logits])
		Matrix Backward(std::string input, std::string target, Matrix logits);//反向传播函数[输入字符串，目标字符串，logits]
		void ComputeHeadGradients(Matrix logits_afterBackward);//计算预测头的梯度
		//构造函数[构造这个类要用的函数]
		void init(std::string text);//初始化
		void ComputeQKV();//创建QKV矩阵单注意力头
		void ComputeAttentionScores();//计算注意力分数
		float loss(std::string input, std::string target,Matrix logits);//计算损失函数[输入字符串，目标字符串]

		//数据成员---
		std::string text;//内容
		std::vector<float>& getTableTokens(int arrNum) { return TableEmbedding[arrNum]; }//获取表对应token的特征内容[获取某个token的整行]
	private:
		//功能函数---
		void LayerNorm(std::vector<float>& input, std::vector<float>& output);//归一化函数
		//[反向传播得到的reuslt]  [反向传播得到的hidden特征]
		void LayerNormBackward(Matrix &result,Matrix &dhidden);//归一化函数的反向传播
		Matrix matmul(const Matrix& A, const Matrix& B);
		float gelu(float x);
		void check();//用于暂时调试检查是否正确
		Matrix ComputeLogits();//预测头(返回预测的token分数来选择回答什么)
		void LogitsInit();//预测头初始化(初始化预测头的参数)
		std::vector<uint32_t> Encode(const std::string& text) const;//输入字符获取对应的token字节

		//构造函数
		float randomWeight();//随机权重函数
		void AssignPositionEmbedding();//给每个token赋位置信息[赋位置信息的地方]
		void SetResultCode();//设置因果掩码
		Matrix Softmax(Matrix& matrix);//softMax函数

		//数据成员---
		std::vector<uint32_t> tokens;//存储token的vector
		Matrix TableEmbedding;//存储Embedding的表[256x256]
		Matrix PositionEmbedding;//存储位置Embedding的表[MAX_PROCESS_TOKEN_NUMx256]
		Matrix tokenMessage;//得到处理token完毕后的信息组[token.size()x256]
		std::vector<float> gama;//归一化参数gama[在归一化里面训练用]
		std::vector<float> beta;//归一化参数beta[在归一化里面训练用]
		Matrix normalizedMessage;//归一化后的tokenMessage[token.size()x256]
		Matrix score;//注意力表
		Matrix attentionOutput;//注意力输出表
		Matrix WO;//输出投影表[256x256](混合信息的)
		Matrix result;//最终结果表[token.size()x256]
		Matrix WQ;//Q表
		Matrix WK;//K表
		Matrix WV;//V表
		Matrix Q;//存储Q矩阵[token.size()x256]
		Matrix K;//存储K矩阵[token.size()x256]
		Matrix V;//存储V矩阵[token.size()x256]

		//FFN前馈神经网络的参数
		Matrix W1;//第一层权重矩阵[256x1024]
		std::vector<float> b1;//第一层偏置向量[1024]
		Matrix W2;//第二层权重矩阵[1024x256]
		std::vector<float> b2;//第二层偏置向量[256]

		//预测头的参数
		Matrix W_vocab;//预测头的权重矩阵[256x256]
		std::vector<float> b_vocab;//预测头的偏置向量[256]
		Matrix hidden;//预测头的隐藏状态[token.size()x256](模型的内部特征)

		//反向传播参数
		Matrix dW_vocab;//预测头的权重矩阵的梯度[256x256]
		Matrix db_vocab;//预测头的偏置向量的梯度[256]
		Matrix dhidden;//预测头的隐藏状态的梯度[token.size()x256](模型的内部特征的梯度)
		std::vector<float> dgama;//归一化参数gama的梯度[在归一化里面训练用]
		std::vector<float> dbeta;//归一化参数beta的梯度[在归一化里面训练用]
	};

}