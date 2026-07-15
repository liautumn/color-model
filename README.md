# 端到端光谱配方 Transformer

这是一个面向约 10 万条真实“光谱—配方—工艺”数据的纯神经网络项目。模型直接读取目标反射率光谱和生产上下文，一次前向计算生成多套候选配方；不依赖 Kubelka–Munk 反演或 SciPy 数值搜索。

## 模型结构

```text
目标反射率光谱 + 数值工艺 + 类别工艺
                  │
                  ▼
       Spectrum Transformer Encoder
                  │
          多个 Candidate Query
                  │
                  ▼
   配方浓度 + 染料存在概率 + 候选置信度
                  │
                  ▼
       Recipe → Spectrum Transformer
                  │
                  ▼
       重建光谱、排序、输出候选配方
```

联合训练包含：

- 最优候选的配方浓度监督损失
- 染料是否使用的二分类损失
- 真实配方到光谱的正向重建损失
- 候选配方到目标光谱的循环一致性损失
- 光谱一阶差分损失，保护曲线形状
- best-of-K 候选置信度损失
- 有质量门控的候选多样性损失

训练分为两个稳定阶段：先训练 `配方 → 光谱` 正向分支，再冻结该分支训练逆向多候选生成器。冻结后的正向网络仍可把光谱误差梯度传回候选配方，但不会与逆向网络“串通”产生无物理意义的答案。线上推理没有迭代优化。

## 数据格式

CSV 和 Parquet 都支持。10 万条数据推荐 Parquet；安装 `pip install -e '.[parquet]'` 即可。

每行是一个已经实际打样并测量的样本，使用固定波长网格和固定染料输出通道：

```csv
sample_id,split,R_400,R_410,...,R_700,recipe_red,recipe_yellow,recipe_blue,temperature_c,ph,fabric_id,machine_id
S000001,train,0.81,0.82,...,0.73,0.120,0.010,0.000,80.0,7.1,COTTON_A,MACHINE_1
```

要求：

- `R_*` 是反射率，不是 RGB 或未经校正的仪器强度
- 配方列保存绝对用量，例如 `% owf` 或 g/L
- 所有样本使用相同波长网格
- 染料列顺序和上限在配置中固定
- `split` 必须按生产日期、染料批次、布料批次或订单批次划分，不能只随机拆行，否则会严重高估泛化效果
- 训练集拟合归一化参数与类别词表，验证集和测试集不会参与

推荐约 10 万条数据的初始划分：80% 训练、10% 验证、10% 测试。最终测试集尽量使用更新的生产批次。

配置示例位于 [examples/config.100k.json](examples/config.100k.json)。其中每个配方通道都需要明确：

```json
{
  "name": "RED_01",
  "column": "recipe_red",
  "max_amount": 2.0,
  "dose_step": 0.001
}
```

模型用 `sigmoid × max_amount` 保证输出不小于 0 且不超过工艺上限；推理后再按照 `dose_step` 转为实际可称量值。

## 安装与运行

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[all,dev]'
```

先生成一套可运行的合成数据：

```bash
color-recipe demo --output demo-data --rows 5000
```

训练：

```bash
color-recipe train \
  --config demo-data/config.json \
  --data demo-data/data.csv \
  --output artifacts/demo
```

预测文件使用与训练相同的光谱和上下文字段，但不需要配方列和 `split` 列：

```bash
color-recipe predict \
  --artifact artifacts/demo \
  --input target.csv \
  --output predictions.jsonl \
  --top-k 4 \
  --colour-metrics \
  --batch-mass-kg 100
```

当单位包含 `%` 且提供 `--batch-mass-kg` 时，输出会额外给出每种染料的称量克数。每个候选包含：

- 实际浓度与归一化占比
- 染料存在概率
- 模型置信度
- 内置正向模型重建光谱
- 重建光谱 RMSE
- 可选的称量克数

测试集评估：

```bash
color-recipe evaluate \
  --artifact artifacts/demo \
  --data demo-data/data.csv \
  --split test \
  --colour-metrics \
  --output artifacts/demo/test-metrics.json
```

主要指标包括首选配方 MAE、候选集合 oracle MAE、染料存在 F1、光谱 RMSE 均值及 P50/P90/P95。启用 `--colour-metrics` 后还会计算 D65、A、FL11 等配置光源下的 CIE ΔE00；色彩计算只用于验证和报告，不参与模型生成。

## 10 万条数据的建议配置

默认生产模板采用：

- `d_model=128`
- 8 个注意力头
- 4 层光谱编码器
- 3 层配方候选解码器
- 3 层配方编码器和 2 层光谱解码器
- 5 套候选配方
- batch size 256
- AdamW、余弦退火、warmup、梯度裁剪和混合精度

单张 16 GB 以上 NVIDIA GPU 通常足够运行这一级别的模型；实际显存还取决于波长数量、染料数量、上下文字段和 batch size。CPU 和 Apple MPS 也可运行，但训练会明显更慢。

如果配方通道超过约 50 个，可以先把 `d_model` 调到 192 或 256，并根据显存降低 batch size。不要因为数据量大就盲目增加层数，应以按批次留出的验证集指标为准。

## 模型文件

训练产物不是一个不透明 pickle，而是一个目录：

```text
artifact/
  config.json
  preprocessor.json
  model.pt
  training.json
  evaluation.json
  metadata.json
```

`metadata.json` 保存版本、依赖版本、原始数据指纹和各文件 SHA-256。加载时默认校验，权重使用 `weights_only=True` 读取。

## 使用边界

- 模型只能输出配置中存在且训练过的染料，不能识别未知染料
- 未见过的新布料、新染料体系或完全不同工艺属于分布外输入，应先采集覆盖数据再重训
- 同色可能对应多套配方，因此系统返回候选集合，而不是宣称存在唯一答案
- 模型可以显著减少试配次数，但投产前仍需实际小样、复测和质检
- 荧光增白剂、荧光染料和仪器 UV 条件必须作为独立特征或独立模型处理
