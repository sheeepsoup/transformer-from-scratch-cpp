#include"tokenizer.h"

namespace TokenizerNS
{
	//功能函数*-------------
	void Tokenizer::LayerNorm(std::vector<float>& input, std::vector<float>& output)//计算归一化函数
	{
		float mean = 0.0f;
		float variance = 0.0f;
		int size = input.size();
		// 计算均值
		for (float val : input) {
			mean += val;
		}
		mean /= size;
		// 计算方差
		for (float val : input) {
			variance += (val - mean) * (val - mean);
		}
		variance /= size;
		float epsilon = 1e-5f; // 防止除以零
		float stddev = sqrt(variance + epsilon);
		// 标准化
		for (int i = 0; i < size; ++i) {
			output[i] = ((input[i] - mean) / stddev) * gama[i] + beta[i];
		}


	}
	Matrix Tokenizer::matmul(const Matrix& A, const Matrix& B) {
		int rowsA = A.size();
		int colsA = A[0].size();
		int colsB = B[0].size();
		Matrix result(rowsA, std::vector<float>(colsB, 0.0f));
		for (int i = 0; i < rowsA; ++i) {
			for (int j = 0; j < colsB; ++j) {
				for (int k = 0; k < colsA; ++k) {
					result[i][j] += A[i][k] * B[k][j];
				}
			}
		}
		return result;
	}
	//初始化函数
	void Tokenizer::init(std::string text)
	{
		tokens.clear();//清空tokens向量
		TableEmbedding.resize(256, std::vector<float>(256, 0.0f));//初始化Table为256x256的二维向量，并将所有元素初始化为0
		PositionEmbedding.resize(MAX_PROCESS_TOKEN_NUM, std::vector<float>(256, 0.0f));//初始化PositionEmbedding为MAX_PROCESS_TOKEN_NUMx256的二维向量，并将所有元素初始化为0.0f
		this->text = text;
		for (unsigned char byte : text) {//把字符串中的每个字节转换为uint32_t类型的token，并存储在tokens向量中
			tokens.push_back(static_cast<uint32_t>(byte));
		}
		tokenMessage.resize(tokens.size(), std::vector<float>(256, 0.0f));//初始化tokenMessage为tokens.size()x256的二维向量，并将所有元素初始化为0.0f
		//初始化Embedding表
		for (int i = 0; i < 256; ++i) {
			for (int j = 0; j < 256; ++j) {
				TableEmbedding[i][j] = randomWeight();
			}
		}
		//初始化位置Embedding表
		for (int i = 0; i < MAX_PROCESS_TOKEN_NUM; ++i) {
			for (int j = 0; j < 256; ++j) {
				PositionEmbedding[i][j] = randomWeight();
			}
		}
		//初始化归一化参数
		//初始化gama和beta为256维向量，并将所有元素初始化为1.0f和0.0f
		gama.resize(256, 1.0f);
		beta.resize(256, 0.0f);

		//给每个token赋位置信息[赋位置信息的地方]
		AssignPositionEmbedding();
		//对tokenMessage进行归一化处理
		for (int i = 0; i < tokenMessage.size(); ++i) {
			LayerNorm(tokenMessage[i], tokenMessage[i]);
		}
		//计算QKV
		ComputeQKV();

	}
	//获取随机数
	float Tokenizer::randomWeight() {
		static std::mt19937 gen(42);//seed
		static std::normal_distribution<float> dist(0.0f, 0.02f);
		return dist(gen);
	}



	//构造函数*-------------
	//计算QKV
	void Tokenizer::ComputeQKV() {
		// 计算Q、K、V矩阵
		Q = matmul(tokenMessage, TableEmbedding);
		K = matmul(tokenMessage, TableEmbedding);
		V = matmul(tokenMessage, TableEmbedding);
	}
	//计算注意力分数
	void Tokenizer::ComputeAttentionScores() {
		//倒置K[倒置的原因就是维度匹配能用上*的函数]
		Matrix KT = K;
		for (int i = 0; i < KT.size(); ++i) {
			for (int j = 0; j < KT[i].size(); ++j) {
				KT[i][j] = K[j][i];
			}
		}
		Matrix score = matmul(Q, KT); // Q*K^T  [token.size() * token.size()]
		for (int i = 0; i < score.size(); ++i) {
			for (int j = 0; j < score[i].size(); ++j) {
				score[i][j] /= sqrt(256.0f); // 缩放[除以根号256是由于分数都是由256项乘积相加得到的]
			}
		}
	}

	//给每个token赋位置信息[赋位置信息的地方]
	void Tokenizer::AssignPositionEmbedding()
	{
		// 实现位置Embedding的赋值逻辑
		for (int i = 0; i < tokens.size() && i < MAX_PROCESS_TOKEN_NUM; ++i) {
			for (int j = 0; j < 256; ++j) {
				tokenMessage[i][j] = TableEmbedding[tokens[i]][j] + PositionEmbedding[i][j];//将token的Embedding和位置Embedding相加，得到最终的token信息[包含位置信息]
			}
		}
	}
}
