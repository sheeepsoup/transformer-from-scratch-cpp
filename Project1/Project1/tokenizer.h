#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include<iostream>
#include<glm/glm/glm.hpp>
#include <random>
#define MAX_PROCESS_TOKEN_NUM 128//一次处理的最大token数量[赋位置信息的地方]
using Matrix = std::vector<std::vector<float>>;

namespace TokenizerNS
{

	class Tokenizer
	{
	public:
		//功能函数---[一般给外面用]


		//构造函数[构造这个类要用的函数]
		void init(std::string text);//初始化
		void ComputeQKV();//创建QKV矩阵单注意力头
		void ComputeAttentionScores();//计算注意力分数


		//数据成员---
		std::string text;//内容
		std::vector<float>& getTableTokens(int arrNum) { return TableEmbedding[arrNum]; }//获取表对应token的特征内容[获取某个token的整行]
	private:
		//功能函数---
		void LayerNorm(std::vector<float>& input, std::vector<float>& output);//归一化函数
		Matrix matmul(const Matrix& A, const Matrix& B);


		//构造函数
		float randomWeight();//随机权重函数
		void AssignPositionEmbedding();//给每个token赋位置信息[赋位置信息的地方]

		//数据成员---
		std::vector<uint32_t> tokens;//存储token的vector
		Matrix TableEmbedding;//存储Embedding的表[256x256]
		Matrix PositionEmbedding;//存储位置Embedding的表[MAX_PROCESS_TOKEN_NUMx256]
		Matrix tokenMessage;//得到处理token完毕后的信息组[token.size()x256]
		std::vector<float> gama;//归一化参数gama[在归一化里面训练用]
		std::vector<float> beta;//归一化参数beta[在归一化里面训练用]
		Matrix normalizedMessage;//归一化后的tokenMessage[token.size()x256]
		Matrix Q;//存储Q矩阵[token.size()x256]
		Matrix K;//存储K矩阵[token.size()x256]
		Matrix V;//存储V矩阵[token.size()x256]
	};

}