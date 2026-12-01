#include "tokenizer.h"
#include<string>
int main() {
	TokenizerNS::Tokenizer model;
	model.init("AB");

	std::string text = "ABC";
	std::string input = "AB";
	std::string target = "BC";
	// 计算损失
	Matrix logits = model.Forward(text);

}