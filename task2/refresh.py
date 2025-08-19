import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# 1. 取一个现成的 BERT Encoder，省掉手写 Transformer
model_name = "bert-base-uncased"
tok = AutoTokenizer.from_pretrained(model_name)
bert = AutoModel.from_pretrained(model_name)

# 2. 一句真实句子 → 输入 ids
text = "I love learning."
ids = tok(text, return_tensors="pt")["input_ids"]      # [1, 5]（含[CLS][SEP]）
print("token ids:", ids)

# 3. 前向：得到最后一层 hidden states
bert.train()                                           # 打开 dropout
output = bert(ids).last_hidden_state                   # [1, 5, 768]

# 4. 构造一个“真实任务”：预测下一个 token（语言模型）
#    把最后一个 token 的 hidden 拿去分类到词表
logits = nn.Linear(768, bert.config.vocab_size)(output)   # [1, 5, vocab]

# 5. 构造真实标签：把输入右移 1 位
labels = ids.roll(shifts=-1, dims=1)                      # [1, 5]
loss_fct = nn.CrossEntropyLoss()
loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

# 6. 反向传播 → 所有权重（包括 Encoder 里的 W_Q/K/V）一起更新
loss.backward()
print("loss:", loss.item())

# 7. 查看某个权重梯度确实被计算了
w_q_grad_sample = bert.encoder.layer[0].attention.self.query.weight.grad
print("W_Q 部分梯度范数:", w_q_grad_sample.norm().item())

# 8. 优化器再走一步（演示）
optimizer = torch.optim.AdamW(bert.parameters(), lr=2e-5)
optimizer.step()
optimizer.zero_grad()
print("step 完成，权重已自动更新")