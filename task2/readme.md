# 权重更新原理

用来理解transformer架构中，如何得到Q、K、V，即通过输入语句text，编码为词向量x\
x由词含义和位置拼接而成

$$
Q=W_Q * x
$$

$$
K=W_K * x
$$

$$
V=W_V * x
$$

我经过搜索，发现很多都是提到这三个权重是后面损失更新而来，却没有具体的表示这些是怎么计算，具体的计算过程没有展示，带来了很多困惑，因此我写了这么一个简单代码，解释更新过程具体内容。

### 第一部分-下载模型，tokennizer向量化工具和网络结构（含权重）
```python
model_name = "bert-base-uncased"
tok = AutoTokenizer.from_pretrained(model_name)
bert = AutoModel.from_pretrained(model_name)
```

第一行的作用是定义要使用的模型名称\
第二行的作用是根据模型名称查找文件或下载文件\
第三行也是根据模型名称查找文件或下载文件\
不同点是，第二行获得的是tokenizer，一个将句子向量化的工具；第三行获得的是一个网络结构，包含权重，即&nbsp;&nbsp;W_q、W_k、W_v


### 第二部分- 确定输入
```python

text = "I love learning."
ids = tok(text, return_tensors="pt")["input_ids"]      # [1, 5]（含[CLS][SEP]）
print("token ids:", ids)
```

第一行定义一个变量代表输入\
第二行调用tok，即第一部分定义的\
tok(...) 的本质\
tok 是一个 BertTokenizerFast 实例，调用时会执行其父类方法 __call__，签名如下（简化）：\
```python
__call__(
    text,                         # 必填---进行向量化的文本
    text_pair=None,               # 可选的第二段文本
    add_special_tokens=True,      # 是否自动加 [CLS]/[SEP]
    max_length=None,              # 最大长度
    padding=False/True/'max_length', # 是否/如何 pad
    truncation=False/True,        # 超长时是否截断
    return_tensors=None,          # 返回类型
    ...
) -> BatchEncoding
```

我们这里的return_tensors="pt"，就是定义返回类型\
```python
#1.默认返回格式-Python list
tok("I love learning.")["input_ids"]
# 返回 [101, 1045, 2293, 4083, 1012, 102]
```

```python
#2.定义格式pt- PyTorch Tensor
tok("I love learning.", return_tensors="pt")["input_ids"]
# 返回 tensor([[101, 1045, 2293, 4083, 1012, 102]], dtype=torch.int64)
# 类型是 torch.LongTensor，可以直接放进 model(input_ids=tensor) 里。
```
这一步的作用就是将一维列表---改为了二维矩阵\
总的来说，就是将输入改编为张量形式---ids

### 第三部分
```python
bert.train()                                           
output = bert(ids).last_hidden_state   
```
这里的第一行，并不是开始训练，而是将bert切换到训练模式；\
第二行，分为几个阶段展示\
\
#### 第一个阶段-ids\
ids在第二部分被定义，类型为【1，6】的矩阵，因为BERT 的 tokenizer 会自动在用户输入前后各加一个特殊 token，所以被分为6个词而不是4个。\

#### 第二个阶段-embeddings\
输入：ids-【1，6】\
输出： emb-【1，6，768】-----每个词被变成768维的向量

#### 第三个阶段-12 层 Transformer Encoder\
输入：emb-【1，6，768】\
| 子步骤                       | 输入形状                      | 关键内部张量                           | 输出形状        | 说明              |
| ------------------------- | ------------------------- | -------------------------------- | ----------- | --------------- |
| Multi-Head Self-Attention（多头自注意力） | `[1,6,768]`               | Q,K,V `[1,6,768]` → 12×\[1,6,64] | `[1,6,768]` | 12 头注意力再 concat（拼接） |
| Add & LayerNorm           | `[1,6,768]` + `[1,6,768]` | `[1,6,768]`                      | 残差 + 归一化    |                 |
| Feed-Forward              | `[1,6,768]`               | 两层线性 768→3072→768                | `[1,6,768]` | 非线性变换           |
| Add & LayerNorm           | `[1,6,768]` + `[1,6,768]` | `[1,6,768]`                      | 残差 + 归一化    |                 |


##### 这里第一个子步骤-多头注意力：\
1️⃣ 线性映射 → Q, K, V\
输入：emb[1, 6, 768]\
   ↓ 三个独立 Linear(768→768)\
Q, K, V  各 [1, 6, 768]
（注意：官方实现把 768→768 一次性切头，但逻辑上等价于「先映射再分头」）

2️⃣ 分头（reshape + transpose）\
Q [1, 6, 768] → reshape → [1, 6, 12, 64] → transpose(1,2) → [1, 12, 6, 64]\
K, V 同理得到 [1, 12, 6, 64]\
• 第 1 维：batch（输入句子数）--这里一句text\
• 第 2 维：num_heads(头数)  --这里12个头\
• 第 3 维：seq_len（单词数） --这里6个词\
• 第 4 维：head_dim（单词维度）  --这里每个词本来768，分头后64

3️⃣ Scaled Dot-Product Attention（并行 12 头）(普通注意力机制原理)\
scores = (Q @ K.transpose(-2,-1)) / √64     # [1, 12, 6, 6]，√64，是√seq_len<sup>2</sup>\
attn   = softmax(scores, dim=-1)           # [1, 12, 6, 6]，这一行dim=-1代表对每一行进行softmax\
out    = attn @ V                           # [1, 12, 6, 64]\

4️⃣ 合并多头（concat + 线性）
out.transpose(1,2).reshape([1, 6, 768])  # 把12×64拼回768\
Linear(768→768)                           # 输出 [1, 6, 768]

5️⃣ 残差 + LayerNorm\
output = LayerNorm(emb + out)              # 形状仍为 [1, 6, 768]\
emb和out相加，为了不忘记初始信号\
layernorm是用来将一个词的768个维度归一；均值为0，方差为1.

##### 第二个子步骤-Add & LayerNorm：\
是将输入x于第一步子注意力之后得到的结果进行残差归一\
x_attn =Attention(x) + x\
输出：x_norm_attn # [1, 6, 768]

##### 第三个子步骤-Feed-Forward（两层全连接 + 激活）：\
可以分解为：\
1.升维：```Linear1 = nn.Linear(768, 3072)```,将原本的768维升为4杯，具体公式为```y=w*x+b```，w和b为随机初始化的权重和偏置。\
2.激活函数激活：```y = F.gelu(y) ```，比relu函数平滑\
3.降维：第一步的反过程。\
作用：不改变形状的基础上，通过添加网络层结构，增加表达能力。\
输出：x_ffn # [1, 6, 768]

##### 第四个子步骤-Add & LayerNorm：\
输入：x_ffn + x_norm_attn\
输出：x_out


### 第四部分
```python
#    把最后一个 token 的 hidden 拿去分类到词表
logits = nn.Linear(768, bert.config.vocab_size)(output)   # [1, 5, vocab]
```
这里跟前面升维干的事情一致，把768个维度，转变为总的词汇数，从而判断下一个词汇那个词的概率最高


### 第五部分
```python
# 5. 构造真实标签：把输入右移 1 位
labels = ids.roll(shifts=-1, dims=1)                      # [1, 5]
loss_fct = nn.CrossEntropyLoss()
loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
```
这里第一行dims=1，代表移动第二列，即对应单词的那一列，这个句子由四个词，包括首尾就有6个token；\
shifts=-1,代表向左移动元素，此时原本的首位ids【0】就变成了labels【5】，图像表示就是：\
| 下标     | 0      | 1    | 2        | 3        | 4      | 5      |
| ------ | ------ | ---- | -------- | -------- | ------ | ------ |
| ids    | \[CLS] | I    | love     | learning | .      | \[SEP] |
| labels | I      | love | learning | .        | \[SEP] | \[CLS] |

第二行是选择损失函数，这里选择了CrossEntropyLoss函数

第三行可以分为几个小阶段：\
#### 1-张量回顾
logits【1，6，词汇量数】（后面用vocal_size代替）\
labels【1，6】

#### 2-.view(-1, logits.size(-1))
第一个-1，代表将logits前两维合并，logits.size(-1)就是vocal_size\
【1，6，vocal_size】➡【6，vocal_size】

#### 3-.view(-1)
这里表示将labels前两维合并\
【1，6】➡【6】

#### 4-损失计算
loss = - log softmax(logits[0, 0, labels[0]])  # 第 1 个 token\
     - log softmax(logits[0, 1, labels[1]])  # 第 2 个 token
     ...\

先对每一维做softmax，再取正确位置的概率，取负对数，六个位置只计算前五个，最后一个因为后面不用预测，取labels【5】=-100，自动忽略。

### 第六部分

```python
# 6. 反向传播 → 所有权重（包括 Encoder 里的 W_Q/K/V）一起更新
loss.backward()
print("loss:", loss.item())
```

这里loss是一个标量，为folat型或者double型，第一行的作用就是求出loss对于前面所有可变权重的梯度，比如：\
d_loss / d_W_Q   形状  [768, 768]\
d_loss / d_b_Q   形状  [768]\
d_loss / d_W_K   形状  [768, 768]\
...\
这些梯度形状都不一定相同\
具体计算公式过于复杂，这里就不具体描述

第二行把标量 loss 转成 Python 浮点数并打印


### 第七部分

```python
# 7. 查看某个权重梯度确实被计算了
w_q_grad_sample = bert.encoder.layer[0].attention.self.query.weight.grad
print("W_Q 部分梯度范数:", w_q_grad_sample.norm().item())
```

这里展示了一个梯度，可以用文件夹的形式展示：\

```text
bert
├─ encoder          <!-- 12 层 Transformer Encoder 容器 -->
│  └─ layer         <!-- nn.ModuleList，索引 0~11 -->
│     └─ [0]        <!-- 第 0 层 -->
│        └─ attention
│           └─ self <!-- 多头自注意力 -->
│              └─ query
│                 ├─ weight  <!-- 线性映射 Q 的权重 [768, 768] -->
│                 └─ bias    <!-- 偏置向量 [768] -->
```

### 第八部分

```python
# 8. 优化器再走一步（演示）
optimizer = torch.optim.AdamW(bert.parameters(), lr=2e-5)
optimizer.step()
optimizer.zero_grad()
print("step 完成，权重已自动更新")
```

这一部分才是更新权重的操作\
第一行创建 AdamW 优化器\
作用域：bert 里 所有可训练参数（包括 Embedding、12 层 Transformer 的全部 W_Q/K/V、LayerNorm、Feed-Forward、以及第 4 步新加的 Linear 头）。\
lr=2e-5 是学习率，也是 BERT 微调常用值。

第二行根据计算的梯度更新一次权重

第三行将梯度归0，便于下一次更新，防止梯度爆炸

最后输出更新。

