#include "tokenizer.h"
#include<string>
int main() {
	TokenizerNS::Tokenizer model;
	model.init("AB");

	std::string text = "ABC";
	std::string input = "AB";
	std::string target = "C";
	// 计算损失
	Matrix logits = model.Forward(input);
	float loss = model.loss(input, target, logits);
	Matrix backward_logits = model.Backward(input, target, logits);
	//接下来通过hidden的最后一行的特征
	model.ComputeHeadGradients(backward_logits);
}