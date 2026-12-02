/*
记得后面把损失计算改成所有位置功能计算损失[目前只是ABC 输入AB预测C  后面改成输入AB预测BC效率更高]
*/

#include"tokenizer.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace TokenizerNS
{
	//功能函数*-------------\---------------------------/----------------------------
	//归一化函数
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
	//矩阵乘法函数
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
		TableEmbedding.resize(256, std::vector<float>(256, 0.0f));//初始化Table为256x256的二维向量，并将所有元素初始化为0
		PositionEmbedding.resize(MAX_PROCESS_TOKEN_NUM, std::vector<float>(256, 0.0f));//初始化PositionEmbedding为MAX_PROCESS_TOKEN_NUMx256的二维向量，并将所有元素初始化为0.0f
		this->text = text;
		
	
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
		//初始化WO
		WO.resize(256, std::vector<float>(256, 0.0f));
		for (int i = 0; i < 256; ++i) {
			for (int j = 0; j < 256; ++j) {
				WO[i][j] = randomWeight();
			}
		}
		//初始化WQ Wk WV
		WQ.resize(256, std::vector<float>(256, 0.0f));
		WK.resize(256, std::vector<float>(256, 0.0f));
		WV.resize(256, std::vector<float>(256, 0.0f));
		for (int i = 0; i < 256; ++i) {
			for (int j = 0; j < 256; ++j) {
				WQ[i][j] = randomWeight();
				WK[i][j] = randomWeight();
				WV[i][j] = randomWeight();
			}
		}
		//初始化归一化参数
		//初始化gama和beta为256维向量，并将所有元素初始化为1.0f和0.0f
		gama.resize(256, 1.0f);
		beta.resize(256, 0.0f);

		
		
		//初始化FFN的参数
		W1.resize(256, std::vector<float>(1024, 0.0f));
		for (int i = 0; i < 256; ++i) {
			for (int j = 0; j < 1024; ++j) {
				W1[i][j] = randomWeight();
			}
		}
		b1.resize(1024, 0.0f);
		W2.resize(1024, std::vector<float>(256, 0.0f));
		for (int i = 0; i < 1024; ++i) {
			for (int j = 0; j < 256; ++j) {
				W2[i][j] = randomWeight();
			}
		}
		b2.resize(256, 0.0f);
		
		//暂时检查
		//check();
			//初始化预测头
		LogitsInit();

		dW_vocab.resize(256, std::vector<float>(256, 0.0f));//初始化预测头的权重矩阵的梯度为256x256的二维向量，并将所有元素初始化为0.0f
		//初始化预测头的隐藏状态的梯度为tokens.size()x256的二维向量，并将所有元素初始化为0.0f
		dhidden.resize(tokens.size(), std::vector<float>(256, 0.0f));
		db_vocab.resize(tokens.size(), std::vector<float>(256, 0.0f));//初始化预测头的偏置向量的梯度为256维向量，并将所有元素初始化为0.0f
		
	}
	//前向传播函数[输入字符串，输出logits]
	Matrix Tokenizer::Forward(std::string text) {
		tokens.clear();//清空tokens向量
		
		
		for (unsigned char byte : text) {//把字符串中的每个字节转换为uint32_t类型的token，并存储在tokens向量中
			tokens.push_back(static_cast<uint32_t>(byte));
		}

		tokenMessage.resize(tokens.size(), std::vector<float>(256, 0.0f));//初始化tokenMessage为tokens.size()x256的二维向量，并将所有元素初始化为0.0f
		//给每个token赋位置信息[赋位置信息的地方]
		AssignPositionEmbedding();
		//存储原message
		Matrix retokenMessage = tokenMessage;
		//对tokenMessage进行归一化处理
		for (int i = 0; i < tokenMessage.size(); ++i) {
			LayerNorm(tokenMessage[i], tokenMessage[i]);
		}
		//计算QKV
		ComputeQKV();
		ComputeAttentionScores();//计算注意力分数[QKV的]
		SetResultCode();//设置因果掩码[读到前面的和后面内容无关先]
		score  = Softmax(score);//softMax函数[将分数转换为权重]
		attentionOutput = matmul(score, V);//计算注意力输出[score*V]
		
		Matrix projected = matmul(attentionOutput, WO);//计算输出投影[attentionOutput*WO]
		//初始化result
		result = tokenMessage;
		for (int i = 0; i < result.size(); ++i) {
			for (int j = 0; j < result[i].size(); ++j) {
				result[i][j] = retokenMessage[i][j] + projected[i][j];//这个地方用retokenMessage是因为要加上原始的tokenMessage[包含位置信息]，而不是归一化后的tokenMessage
			}
		}
		//存储原result 
		Matrix reResult = result;
		//对result进行归一化处理
		for (int i = 0; i < result.size(); ++i) {
			LayerNorm(result[i], result[i]);
		}
		//进入前馈神经网络FFN
		Matrix value = matmul(result, W1);
		for (int i = 0; i < value.size(); ++i) {
			for (int j = 0; j < value[i].size(); ++j) {
				value[i][j] += b1[j];
			}
		};
		for (int i = 0; i < value.size(); ++i) {
			for (int j = 0; j < value[i].size(); ++j) {
				value[i][j] = gelu(value[i][j]);
			}
		}
		//再进行第二次W2
		Matrix ffnOutput = matmul(value, W2);
		for (int i = 0; i < ffnOutput.size(); ++i) {
			for (int j = 0; j < ffnOutput[i].size(); ++j) {
				ffnOutput[i][j] += b2[j];
			}
		}
		//将FFN的输出与原始result相加
		for (int i = 0; i < result.size(); ++i) {
			for (int j = 0; j < result[i].size(); ++j) {
				result[i][j] = reResult[i][j] + ffnOutput[i][j];//这个地方用reResult是因为要加上原始的result，而不是归一化后的result
			}
		}

		//把result给了hidden[预测头的隐藏状态]，以便后续计算logits
		hidden = result;
		//对hidden进行归一化处理
		for (int i = 0; i < hidden.size(); ++i) {
			LayerNorm(hidden[i], hidden[i]);
		}

		//调用预测头计算logits
		Matrix logits = ComputeLogits();

		

		return logits;
	}
	//反向传播函数[输入字符串，目标字符串，logits]
	Matrix Tokenizer::Backward(std::string input, std::string target, Matrix logits) {
		//先计算256个的梯度
		std::vector<float> grad_logits(256, 0.0f);
		uint32_t target_token = static_cast<unsigned char>(target[0]);//得到预测的token编号[目标token]
		Matrix softmax_logits = Softmax(logits);//拿到softmax的概率
		grad_logits = softmax_logits.back();//获取预测的分布[只拿输入的最后一个来预测下一个字符[这个字符的答案对应的编号的字节]]
		//对正确答案的那一项-1,反向传播的梯度调整
		grad_logits[target_token] -= 1.0f;//注意这里是因为更新方向与梯度方向相反的,正数会减小这个值,负数会增大这个值(因为更新规则是新值 = 旧值 - 学习率 * 梯度)
		//构建一个前面全是0只有后面是有效信息的矩阵[方便后面改成所有位置共同计算的]
		Matrix grad_logits_matrix(logits.size(), std::vector<float>(logits[0].size(), 0.0f));
		grad_logits_matrix.back() = grad_logits;
		return { grad_logits_matrix };//返回梯度表
	}
	//预测头的梯度计算[输入logits经过反向传播后的梯度]
	void Tokenizer::ComputeHeadGradients(Matrix logits_afterBackward) {
		//取经过反向传播后的logits的最后一行作为预测头的梯度
		Matrix grad_logits = { logits_afterBackward.back() };//取最后一行作为预测头的梯度[1x256](后面要改)
		Matrix hidden_logits = { hidden.back() };//取最后一行作为预测头的输入[1x256](后面要改)
		//逐个计算dw
		for (int i = 0; i < 256; ++i) {
			for (int j = 0; j < 256; ++j) {
				dW_vocab[i][j] = hidden_logits[0][i] * grad_logits[0][j];//特称*梯度得到要修改的大小
			}
		}
		//计算db偏置矩阵
		for (int j = 0; j < 256; ++j) {
			db_vocab[0][j] = grad_logits[0][j];//梯度就是要修改的大小
		}
		dhidden.assign(hidden.size(), std::vector<float>(256, 0.0f));//初始化dHidden为与hidden相同大小的矩阵，并将所有元素初始化为0.0f
		for (size_t i = 0; i < hidden.size(); ++i) {//遍历hidden[例如token为ABC,先遍历A->B->C]
			for (size_t a = 0; a < 256; ++a) {//这个字对应的256个特征
				for (size_t b = 0; b < 256; ++b) {//第几个候选字节
					dhidden[i][a] += logits_afterBackward[i][b] * W_vocab[a][b];
				}
			}
		}
		//将dhidden经过归一化处理,得到reulst梯度
		//这里归一化由于是反向传播所有不能用之前的函数

		

	}
	//归一化的反向函数
	void Tokenizer::LayerNormBackward(Matrix& result, Matrix& dhidden) {
		//计算均值和方差
		std::vector<float> mean(result.size(), 0.0f);//存储每一行的均值
		for (int i = 0; i < result.size(); ++i) {
			mean[i] = 0.0f;
			for (int j = 0; j < result[i].size(); ++j) {
				mean[i] += result[i][j];
			}
			mean[i] /= result[i].size();
		}//计算方差
		std::vector<float> variance(result.size(), 0.0f);
		for (int i = 0; i < result.size(); ++i) {
			variance[i] = 0.0f;
			for (int j = 0; j < result[i].size(); ++j) {
				variance[i] += (result[i][j] - mean[i]) * (result[i][j] - mean[i]);
			}
			variance[i] /= result[i].size();
		}
		std::vector<float> invStd(result.size(), 0.0f);
		//接下来算标准差的倒数
		Matrix xhat = result; //xhat = (特征 - 均值) / 标准差
		for (size_t i = 0; i < result.size(); ++i) {
			invStd[i] = 1.0f / std::sqrt(variance[i] + 1e-5f);

			for (size_t j = 0; j < result[i].size(); ++j) {
				xhat[i][j] = (result[i][j] - mean[i]) * invStd[i];
			}
		}
		//result:原始特征
		//xhat:标准化后的特征
		//dhidden:交给预测头的特征

	}
	//计算损失函数[输入字符串，目标字符串]
	float Tokenizer::loss(std::string input, std::string target, Matrix logits) {
		//这个logits表格的含义:行[输入的256个字节] 列[输出的256字节的概率]
		//先处理一下logits函数,-最大值每行,防止指数函数计算的时候变的数值离谱(同减一个值经过softmax后无影响)[控制在-无穷~0之间,经过exp函数能之间变成0~1的概率]
		for (int i = 0; i < logits.size(); ++i) {
			float maxVal = *std::max_element(logits[i].begin(), logits[i].end());
			for (int j = 0; j < logits[i].size(); ++j) {
				logits[i][j] -= maxVal;
			}
		}
		//经过softMax, 变成结果句子的概率
		Matrix softmax_logits = Softmax(logits);
		uint32_t target_token = static_cast<unsigned char>(target[0]);//得到预测的token编号[目标token]
		float probability = softmax_logits.back()[target_token];//获取预测的分布[只拿输入的最后一个来预测下一个字符[这个字符的答案对应的编号的字节]]
		
		return -log(probability);//返回损失
	}
	//获取随机数
	float Tokenizer::randomWeight() {
		static std::mt19937 gen(42);//seed
		static std::normal_distribution<float> dist(0.0f, 0.02f);
		return dist(gen);
	}
	//GELU非线性函数
	float Tokenizer::gelu(float x)
	{
		return 0.5f * x *
			(1.0f + std::erf(x / std::sqrt(2.0f)));
	}
	//暂时检查函数
	void Tokenizer::check() {
		//检查归一化参数gama和beta是否正确
		assert(tokens.size() == 2);
		assert(tokens[0] == 65 && tokens[1] == 66);

		assert(result.size() == 2);
		assert(score.size() == 2);

		for (size_t i = 0; i < 2; ++i) {
			// 输出尺寸正确，并且没有 NaN、无穷大
			assert(result[i].size() == 256);

			for (float x : result[i]) {
				assert(std::isfinite(x));
			}

			// 注意力权重必须非负、有限，每行总和约为1
			assert(score[i].size() == 2);

			float sum = 0.0f;
			for (float weight : score[i]) {
				assert(std::isfinite(weight));
				assert(weight >= 0.0f && weight <= 1.0f);
				sum += weight;
			}

			assert(std::abs(sum - 1.0f) < 1e-5f);
		}

		// 第一个位置只能关注自己，不能关注后面的B
		assert(std::abs(score[0][0] - 1.0f) < 1e-5f);
		assert(std::abs(score[0][1]) < 1e-6f);

		std::cout << "基本检查通过：输出为2x256，注意力权重满足要求\n";
	}
	//预测头
	Matrix Tokenizer::ComputeLogits() {
		Matrix logits = matmul(hidden, W_vocab);
		for (int i = 0;i < logits.size();++i) {
			for (int j = 0;j < logits[i].size();++j) {
				logits[i][j] += b_vocab[j];//加偏置
			}
		}
		return logits;//返回结果
	}
	//预测头初始化
	void Tokenizer::LogitsInit() {
		// 初始化预测头的参数
		W_vocab.resize(256, std::vector<float>(256, 0.0f));//清空W_vocab
		for (int i = 0; i < 256; ++i) {
			for (int j = 0; j < 256; ++j) {
				W_vocab[i][j] = randomWeight();
			}
		}
		b_vocab.resize(256, 0.0f);
		hidden.resize(tokens.size(), std::vector<float>(256, 0.0f));//清空hidden
		for (int i = 0; i < hidden.size(); ++i) {
			for (int j = 0; j < hidden[i].size(); ++j) {
				hidden[i][j] = result[i][j];
			}
		}
	}
	//输入字符获取对应的token字节
	std::vector<uint32_t> Tokenizer::Encode(const std::string& text) const
	{
		std::vector<uint32_t> ids;
		ids.reserve(text.size());

		for (unsigned char byte : text) {
			ids.push_back(static_cast<uint32_t>(byte));
		}

		return ids;
	}
	//构造函数*-----------------------------------------/----------------------------
	//计算QKV
	void Tokenizer::ComputeQKV() {
		// 计算Q、K、V矩阵
		Q = matmul(tokenMessage, WQ);
		K = matmul(tokenMessage, WK);
		V = matmul(tokenMessage, WV);
	}
	//计算注意力分数
	void Tokenizer::ComputeAttentionScores() {
		//倒置K[倒置的原因就是维度匹配能用上*的函数]
		Matrix KT;
		KT.resize(256, std::vector<float>(tokens.size(), 0.0f));
		for (int i = 0; i < KT.size(); ++i) {
			for (int j = 0; j < KT[i].size(); ++j) {
				KT[i][j] = K[j][i];
			}
		}
		score = matmul(Q, KT); // Q*K^T  [token.size() * token.size()]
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
	//设置因果掩码
	void Tokenizer::SetResultCode() {
		for (size_t i = 0; i < score.size(); ++i) {
			for (size_t j = 0; j < score[i].size(); ++j) {
				if (j > i) {
					score[i][j] = -1e9f;//负无穷表示后面的内容暂时无效[经过Softmax后会变成0]
				}
			}
		}
	}
	//softMax函数
	Matrix Tokenizer::Softmax(Matrix& matrix)
	{
		Matrix softmax_matrix = matrix;
		for (auto& row : softmax_matrix) {
			if (row.empty()) {
				continue;
			}

			// 找这一行的最大值
			float maxValue = *std::max_element(row.begin(), row.end());

			if (!std::isfinite(maxValue)) {
				throw std::invalid_argument("Softmax 行内需要至少一个有限分数");
			}

			// 减去最大值后取指数，并求和
			float sum = 0.0f;

			for (float& value : row) {
				value = std::exp(value - maxValue);
				sum += value;
			}

			// 转换成权重，每行总和约为 1
			for (float& value : row) {
				value /= sum;
			}
		}
		return softmax_matrix;
	}
}
