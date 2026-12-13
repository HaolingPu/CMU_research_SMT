**Consensus v5 的数据优势为什么没有稳定变成演讲翻译的质量优势？**

2026-09-27；范围：consensus_v5、Hibiki Qwen3.6 matched、word-align matched，英译中、w0.2。本文区分已有实验事实、此次新增审计、解释假设和待做实验。没有重新训练、生成译文或调用付费/额度型评委。本次唯一新 Slurm 作业 10590175 为只读 CPU 审计，2 秒完成，退出码 0。

**判断：已有证据不支持“训练把优势全部抹平了”，也不支持“三个模型已经证明质量等效”。更接近事实的是：consensus 学到了不同的措辞和输出策略，在同领域短音频上有质量指标优势；这些优势在长篇、不同领域的语音上没有稳定转化成更好的质量—延迟表现。训练数据覆盖、流式监督方式、参考译文偏好和共同的识别/术语困难，比“某个学习率填错了”更值得优先查。**

这仍是证据排序，不能把领域差异当成已经隔离验证的唯一原因。

**1．先把“意思差不多”“质量差不多”“没有显著差异”分开**

TASER-ref 主要评估信息是否准确完整，也评流畅度、术语、语法和表达风格；不是字面重合率，也不是纯粹的语义相似度。当前评分输入为原文、最终译文、人工参考，不含音频和输出时间。因此它不会直接评估“是不是等太久才译出来”“过程中是否长时间沉默”等同传体验。[TASER 原始提示词](https://arxiv.org/html/2510.00255v1)

XCOMET 是学习得到的句子质量与错误片段评估模型；MetricX-24 也学习人工质量标注，并支持有参考和无参考输入。这些指标与 TASER 的目标有重叠，但输入、训练方式、误差和分数尺度不同，不能互相替代或直接换算。[XCOMET](https://arxiv.org/abs/2310.10482)、[MetricX-24](https://arxiv.org/abs/2410.03983)

当前 ACL 1920 ms TASER：

| 模型 | 均分，含跳过项 | 评委实际评分 / 跳过 |
|---|---:|---:|
| Consensus v5 | 81.0064 | 468 / 0 |
| Hibiki matched | 81.7778 | 468 / 0 |
| Word-align matched | 81.2051 | 467 / 1 |

Word-align 的空译按既定协议计 1 分。三对 Holm 校正 p 均大于 0.75。Consensus−Hibiki 的逐句 bootstrap 95% CI 为约 [−2.07, +0.55]，Consensus−Word-align 为 [−1.54, +1.16]。这些区间同时允许小幅变好或变差，不是等效检验。若要论证“实用上差不多”，应先定义可接受差距，再做等效/非劣效分析，不能看到不显著后倒选阈值。

本次补充的逐讲话分析更说明“平均接近”不等于“每句相同”：

| ACL 讲话 ID | 句数 | Consensus | Hibiki | Word-align | C−W |
|---|---:|---:|---:|---:|---:|
| 0 | 107 | 77.80 | 79.71 | 81.79 | −3.99 |
| 1 | 82 | 82.67 | 84.83 | 84.65 | −1.98 |
| 2 | 66 | 81.17 | 78.45 | 77.95 | +3.21 |
| 3 | 108 | 82.30 | 83.11 | 79.97 | +2.32 |
| 4 | 105 | 81.54 | 82.22 | 81.23 | +0.31 |

C−W 的逐句绝对评分差均值 9.77 分，171/468 句差至少 10 分，67 句至少 20 分。C−H 对应为 9.63 分、167 句和 74 句。这些是单次评委给出的差异，不可当成人类确认的语义差；但足以否定“平均只差零点几，所以每句话也差不多”的推论。

ACL 只有 5 场讲话。按讲话整体重采样、保留句数权重的探索性 C−W 95% 区间约 [−2.62,+2.12]；5 个簇仍不足以做精确推断，也没有涵盖重复推理/重复评分的不确定性。[新增逐讲话分析](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/taser_talk_sensitivity.json)、[既有 TASER 配对统计](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/taser_comparison_pairwise.csv)

**2．最关键的反证：训练后，同领域上的优势仍然存在**

下面按同一行比较系统；不能跨行直接比较绝对分数。训练/有声书使用 QE，ACL/TED/RealSI 使用 ref；数据分布也不同。除 TASER 1920 外，模型分数为四种 chunk 的均值。

| 数据和设置 | Consensus | Hibiki matched | Word-align matched |
|---|---:|---:|---:|
| 共享 12,400 条训练译文，XCOMET QE ↑ | .6326 | .6057 | .5830 |
| 同一训练译文，MetricX QE ↓ | 2.891 | 3.174 | 3.404 |
| 未见过的 300 条有声书音频，学生 XCOMET QE ↑ | **.5203** | .4950 | .4840 |
| 同一有声书测试，学生 MetricX QE ↓ | **4.251** | 4.388 | 4.429 |
| ACL，学生 XCOMET-ref ↑ | .8015 | .8072 | .8069 |
| ACL，学生 MetricX-ref ↓ | 2.541 | 2.455 | **2.423** |
| TED/Simul-tst，学生 XCOMET-ref ↑ | **.8667** | .8645 | .8635 |
| TED/Simul-tst，学生 MetricX-ref ↓ | 1.934 | 1.944 | 1.912 |
| RealSI，学生 XCOMET-ref ↑，Wiki 四舍五入值 | .725 | .725 | .733 |
| RealSI，学生 MetricX-ref ↓，Wiki 四舍五入值 | 3.68 | 3.63 | 3.43 |

有声书测试来自 196 个训练未使用的录音；不是把训练样本重新拿来测。C−H 的 XCOMET 均差 +.02528，C−W +.03628，既有句子级 Holm p 都为 .00030；MetricX 也支持 C 的平均优势（p=.01840、.00360）。这说明在该评测设置下，学生确实保留了质量优势。[原始同领域均分](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/indomain_scores.tsv)、[配对统计](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/indomain_significance.tsv)

另一方面，“所有外域都打平”也不准确：TED 的 C−W XCOMET 四块平均差约 +.0032，Holm≈.014；ACL 的 MetricX 则 C 比 W 差 .11764，Holm=.01530；RealSI 的 MetricX 也更支持 W。这些是有限范围的、有方向的差异，不能用一句“全都一样”覆盖。原显著性校正仅针对各测试集×level 的三对比较，未覆盖整个探索过程或录音内相关性。[XCOMET 原始统计](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/significance.tsv)、[MetricX 原始统计](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/significance_metricx_ref.tsv)

**3．最有依据的解释：数据覆盖与评测条件变化，而不只是数据条数**

训练源是有声书，12,400 个共享样本平均音频 23.80 秒，合计约 82 小时。每条只有约 104–106 个目标字符；一组约 130 万目标字符。相比之下，ACL/TED 是连续数分钟至二十多分钟的演讲，RealSI 有自发口语、口音和不流畅表达。领域、语音条件、术语密度、话语结构和持续推理长度都变了。

因此“12.5k 够不够”需要拆成：是否覆盖技术术语和口语？是否包含长对话历史？是否有足够多独立说话人/录音？是否给了足够优化步数？重复更多同类型有声书可以增加训练量，但不一定补齐前三项。

有声书 held-out 实验也同时改变了另外两个因素：每条短音频独立重置模型；评分采用 QE。ACL/TED 连续运行且使用 ref。所以已有结果最强的结论是“优势依赖评测条件”，尚不能把领域、上下文长度、延迟和指标模式各自的贡献分开。统一离线翻译锚点有助比较样本难度，但不能消除这些因素的交互。

Wiki 把结论写成“排除训练因素，确定只有 domain transfer”偏强。更严谨的说法是：**排除了完全学不到优势的解释；仍可能同时存在泛化不足、优化未充分和运行方式不匹配。**

已有 POD/YOU 多源工作很适合验证这里：RUN_BOARD 的最新完成记录为 7,229 条 podcast、7,605 条 YouTube 合格样本，足以构造 4,166 AUD + 4,167 POD + 4,167 YOU 的固定 12,500 条 mix。首先比较同一 consensus 方法的 audiobook-only 与 mix，可以测试覆盖改善；若要进而声称方法优于 Hibiki/W，则需要在新样本集合上重建 matched 基线。本次没有重启或重复提交这条实验链。

**4．训练监督有两个维度：译什么，以及什么时候译**

训练前的 QE 把一条音频对应的所有目标文本拼起来评分，主要回答完整译文好不好。流式学生实际学的是：在当前已听到的音频、此前历史和当前 chunk 边界下，应该输出哪些字，以及什么时候结束/等待。

完整译文更好，不保证每个 prefix 的监督更可学。例如一个很好但需要稍晚才能确认的表达，如果被安排得太早，音频前缀不足以确定它；安排得太晚，又会学到等待和集中输出。将生成文本用于蒸馏本来就包含学习目标分布这一层，但从文本教师到流式语音学生又多了输入信息和时序条件的差异。这是本任务的机制假设，不是现有数据已经证明的错误。[序列级知识蒸馏的原始研究](https://arxiv.org/abs/1606.07947)

现有训练 timing 分析支持存在策略差异：相对匀速输出的字符进度 lag，C=3.88s、H=3.65s、W=3.33s；末块输出字符比例分别 23.4%、22.2%、20.0%。该 lag 是训练数据的描述性代理量，不等同于推理 LongYAAL，也没有证明差异全由文本对齐方法引起。[训练时序结果](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/shared_training_latency.txt)

推理时同 chunk 不等于同延迟。例如 ACL 2880 ms，C 的 LongYAAL 为 3242ms，H=2793ms，W=2514ms。ACL 1920 ms 则 C=2258、H=2275、W=2023，C 并非在每个点都比 H 慢。不能概括成“三组一直差 400–700ms”。

按现有四个测量点线性插值，ACL 2.5s 延迟时，XCOMET C≈.8019、H≈.8112、W≈.8158；TED 2.0s 时 C≈.8699、H≈.8638、W≈.8661，2.5s 时优势消失。这些是描述性插值，没有置信区间，不能替代实测的匹配延迟显著性检验。[质量—延迟核算](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/quick_latency_similarity_noise.txt)

**此次全量 manifest 审计发现一个需要控制的因素：**

| 比较 | 共享条数 | multiplier 相同 | 训练 turn 数相同 | 同一音频文件列表 |
|---|---:|---:|---:|---:|
| C vs W | 12,500 | 1,052（8.42%） | 2,325（18.60%） | 0 |
| C vs H | 12,400 | 1,044（8.42%） | 2,310（18.63%） | 0 |
| W vs H | 12,400 | 12,400（100%） | 12,400（100%） | 12,400 |

音频路径不同本身不证明音频内容不同；但 multiplier 不同直接说明同一原始片段通常具有不同分块。三组全局 multiplier 都近似均匀，两个独立 1–12 均匀抽样本来就只有约 1/12 会一致，所以这不是坏掉的随机数或已证明的系统性偏置。然而 **matched 原始样本不等于 matched 训练音频前缀**。要隔离文本质量或时序的因果作用，后续应按 utterance ID 固定同一分块、同一划分和共享 12,400 条。

此外，multiplier≤4 的样本占约 33%，贡献约 65% 的 assistant turns，却只贡献约 33% 的目标字符。因此“2/3 样本不在测试 chunk 范围，所以低延迟训练严重缺失”也过于简单：等待/结束决策和实质文本监督的覆盖比例不同。这里是字符统计，不是精确 tokenizer token 或 loss 权重统计。[新全量审计，含哈希](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/manifest_audit.json)

优先的结构性消融是“保持 consensus 完整文本，用 word-align 的时序安排它”，并锁定共同音频分块。若在相同延迟下语义分数提高，才支持原时序限制了好文本的收益；如果只是更快、质量不变，贡献是延迟；如果质量下降，则可能存在有效等待与对齐噪声的权衡。不能预先保证更早输出一定更好。

**5．训练过程有没有明显问题？此次能查到的证据是什么？**

已保存的真实 args 审计显示，三组一致使用 Qwen3-Omni-30B-A3B-Instruct、LoRA r32/alpha32 all-linear、lr=1e-4、min_lr=1e-5、warmup=.05、1 epoch、global batch=4、packing max_length=2048、empty_turn_end_w0.2、seed=42；未复用旧 tokenized cache。数据文件和最终导出对应正确。[原审计](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/original_training_audit.txt)

实际数据量不是“三组都训练了同样的 12,400 条”：C/W 各 12,500，H 12,400；共享交集 12,400。训练/验证拆分后 train rows 12,375 / 12,375 / 12,276。约 2,969 / 2,980 / 2,957 个 packed sequences，对应 742 / 745 / 739 个 optimizer steps。约 6M packed tokens 不能说成 6M 受监督目标 tokens，里面含音频表示、提示和未计损失位置。

本次重新读取实际 logging.jsonl，四次验证损失为：

| 模型 | 验证点 1 | 验证点 2 | 验证点 3 | 最后验证 |
|---|---:|---:|---:|---:|
| C | .71673 | .67787 | .66546 | .66088 |
| W | .77342 | .73093 | .71302 | .70922 |
| H | .80787 | .76390 | .74863 | .74677 |

训练 loss 首 10 次日志均值→末 10 次日志均值为 C .936→.670、W 1.063→.727、H 1.097→.753；最后梯度范数有限，学习率已衰减到约 1e-5。没有看到发散、未学习或早停导错模型的迹象。验证 loss 仍在缓慢下降，**不能据此宣布完全收敛，也不能断定严重欠拟合**。

各组验证目标不同，loss 数值不能横向当翻译质量排名；现有随机样本划分也不等于独立录音/说话人的外域验证。延长训练有机会改善拟合，也可能只强化已有措辞/等待习惯。学习率改变是否有用，必须看独立开发集上质量—延迟曲线。

已有 label audit 只检查了每组同一个 utterance：标签来自本组 assistant 内容、外部位置无监督、空 turn 结束符权重 .2。它能排除这个样例上的严重标签错误，不能证明全语料无错。本次没有重做全 token 标签审计。

配置中的 freeze_vit/freeze_aligner=True 不能单凭名字当作“全部音频模块冻结”的证据；需要实际 trainable parameter 清单。如果术语听辨是瓶颈，应先测正确 transcript 条件下是否恢复，再决定是否动音频侧适配，而不是直接增加 LoRA rank。

**6．为什么 BLEU 可以明显提高，而语义指标只小幅变化？**

BLEU 奖励参考译文中的局部 n-gram 重合，并带长度惩罚；它不是意义正确率。你这里中文的字符/词切分和参考表达，都会影响相同意思采用不同说法时得到的分数。BLEU 的提升可以是真实的表达贴合改进，但不能自动换算成相同幅度的语义提升。这种局限有直接研究依据。[BLEU 原始论文](https://aclanthology.org/P02-1040/)、[BLEU 与人工质量不总一致的实证](https://aclanthology.org/E06-1032/)

你自己的参考替换实验比泛泛讲“指标不同”更有说服力：旧基线的 Simul-tst 比较中，把参考换成离线 MuST-C 翻译，C−H 的 BLEU 优势从 4.9 降到 1.1，C−W 从 8.8 降到 2.3。这是参考敏感性的直接证据。不过它使用较早基线，不能把数值原样套到最新 matched trio。

Wiki 的功能字分析发现 76–90% 的额外 4-gram 匹配包含高频语法字，但参考里本来 82.8% 的 4-gram 就含这些字。“包含一个功能字”也不等于整个片段没有语义。因此不能说“90% 的 BLEU 提升都是无意义虚词”。更稳妥的结论是：措辞与参考表达的贴合很可能贡献了优势，具体占比尚未被因果分解。

另外，09-14 NFKC 修复前后的分数不能混用。此次发现新逐句分析的 eval_scores.tsv 仍携带 consensus 的旧原始 BLEU（如 ACL1920 47.545），而统一 NFKC 重算约 52.90；该文件可用于其已验证的 XCOMET/延迟分析，不能直接拿其中 BLEU 与新基线下结论。旧统一表又未包含最新 Hibiki matched，因此本文不拼出一个来源混杂的“最新统一 BLEU 表”。Wiki 所报的当前 BLEU 优势应在同一 scorer、同一 reference 的表上呈现。本文不宣称重新完成了三组统一 BLEU 复算。[原表和旧分数对照](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/corpus_scores.tsv)

**7．训练前的“数据优势”也有选择偏差，不能线性映射成学生优势**

Consensus 的候选输出经过自身 MetricX QE-MAX≤3.0 筛选，另外两个 matched 方法使用这些保留下来的原始 utterance IDs，但各自产生的译文没有经过完全对称的筛选。因此共享输入消除了大量样本选择差异，却没有消除“根据 C 的输出表现选择样本”的条件化效应。

MetricX 训练分数本就受到这个选择影响。XCOMET 独立于筛选模型且同样支持 C，增加了可信度，但两个指标相关，不能把它当作完全独立的随机化证据。C 的训练译文更好这一观察成立；把全部优势归因于生成算法、或者期待训练后仍保留同样数值的差距，则证据不够。

训练前分数评的是被筛选的文本目标，训练后分数评的是新音频上的学生输出。领域、难度、语音识别误差、prefix 可预测性、模型容量和训练分布都介于两者之间。不存在“教师提高 .05 XCOMET，学生就应该提高 .05”的比例律。离线文本教师很强，而流式音频学生必须先听懂，这是额外的不确定性。

**8．术语、长上下文与噪声：有线索，但不能过度解释**

最新错误分析中，ACL 约 22% 的句子落在含拉丁字母错误片段的类别，该类别累计约占 (1−XCOMET) 总量的三分之一。三模型接近；技术词、名字和缩写确实值得检查。但统计累计的是这些句子的全部失分，不等于已证明“三分之一质量损失全部由英文词导致”。正确的术语本身也可能被误标。

已有对 360 个选定 major spans 的盲审来自 Claude agents，不是人工金标准；样本只覆盖特定错误类别，不能外推成“XCOMET 全局有 2/3 假阳性”。它说明需要人工复核；也不能仅凭另一个 LLM 的分歧认定 XCOMET 错了。

不同 chunk 间 C−baseline 逐句分差相关仅 .04–.17，是条件敏感性的证据。chunk 改变了真正可用的信息量和生成轨迹，故这不是同配置重复实验，不能单独测出随机噪声比例。当前 temperature=.6，重复推理很值得补；TASER 也只有每输出一次评分。

旧长上下文研究说明训练≤28.8s、测试数分钟的差距值得重视；但研究涉及旧模型变体，不能把旧重复率移植到当前 v5。把多个短样本 packing 到 2048 也不等于获得连续长讲话经验。teacher forcing 与自由生成历史的差异是合理候选原因，却不是“长输出必然累计错误”的证明；相关研究也发现过自我恢复现象。[Exposure Bias versus Self-Recovery](https://aclanthology.org/2021.emnlp-main.415/)

**9．下一步应按辨别原因的能力安排，而不是先大范围调参**

| 优先级 | 实验 | 关键控制 | 能回答什么 |
|---|---|---|---|
| 先做 | 用现存 200/400/600/final checkpoint 测一个冻结开发子集 | 同 utterances、同解码条件，至少包含短有声书与演讲；测试集不用于选参 | 优势在训练中何时出现？后期变好还是退化？ |
| 先做 | 同一配置重复推理，原 run 加至少两次种子重复；必要时小样本重复 TASER | 先固定 1920，三个系统；按录音配对，报告 seed 方差 | 目前零点几/几千分位差距是否小于重复波动？ |
| 高 | 短/长运行与领域的交叉诊断 | 同一语音材料连续运行 vs 合理边界重置；统一 ref/QE；单独报告首段与后段 | 领域变化和长历史各自贡献多少？重置同时损失上下文，应保留这一限制 |
| 高 | Consensus 文本用 word-align 时序重排 | 共享 12,400、相同 per-ID 音频块、统一划分/训练预算；文本完全不变 | 好文本是否被输出时序限制？收益来自质量还是延迟？ |
| 高 | 固定 N 的 AUD-only vs AUD/POD/YOU mix | 相同方法、过滤原则、训练预算，并匹配时长/文本量；沿用已准备数据 | 覆盖多样性是否比增加相同领域样本有效？ |
| 后做 | 训练轮数与学习率的小规模比较 | 先 1 vs 2 epochs；再验证 5e-5 与 1e-4 等候选，不同时乱改 loss/rank | 是否欠拟合；是否只是学习率/日程不合适？具体最优值目前未知 |
| 后做 | 真正的数据规模实验 | 同分布与过滤；比较 12.5k×2 epoch 与 25k×1 epoch 的近似等 token 预算，再看固定 epoch 曲线 | 独立样本数量收益与额外算力收益如何分开？ |

先利用现存 checkpoint，比立即全部重训便宜，也更能定位“训练越久是否抹平差异”。所有选参用独立开发集合；论文最终测试保持冻结。对空译、重复、遗漏、数字/否定、专名/术语、每轮触及 max_new_tokens=30 的比例分别检查，不能只追一个均分。

若只能新增一项训练消融，优先把“consensus 文本 + 共同分块的 word-align 时序”做干净；若当前重点是提升外域结果，则紧接已有固定 N 多源 mix 实验。多训 epoch、调 LR 有价值，但目前证据不足以把它们排在所有结构性问题之前。

**10．现阶段可以如何表述研究结果**

可支持的表述是：“在这些语料与预算下，consensus 目标文本获得更高 QE 评分；训练后的模型在 held-out 有声书短语音上保留了优势。对于长篇演讲，其优势更多体现在参考措辞贴合，语义质量指标呈小幅、依场景和延迟变化的差异；ACL1920 TASER 未检出显著系统差异。尚未证明等效或普遍的质量优势。”

对训练本身的判断是：“未发现现有审计范围内的明显训练管线错误；一轮 LoRA 完成且损失下降。当前配置是否充分、是否最适合每类数据仍未验证。领域/时长覆盖与文本—时序监督更有直接线索，宜优先做控制实验。”

**证据索引与复现**

此次新增：[审计脚本](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/audit_manifests.py)、[manifest 和损失审计结果](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/evidence/manifest_audit.json)、[逐讲话分析脚本](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/analyze_taser.py)、[逐讲话输出](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/taser_talk_sensitivity.json)。审计只读取指定训练 args、manifests、logging 和 checkpoint iteration，不读取凭据、不改训练数据。原始 JSON/TSV 保存在 evidence/，清单及 SHA-256 见 [文件索引](/Users/haolingpu/Desktop/research/CMU_research_SMT/data_synthesis/reports/training_transfer_diagnosis_20260927/EVIDENCE_INDEX.json)。

阅读的主要 Wiki：`2026-09-training-data-xcomet-scoring`、`2026-09-trained-model-significance`、`2026-09-gigaspeech-indomain-check`、`2026-09-bleu-xcomet-gap-analysis`、`2026-09-hibiki-qwen36-matched`、`2026-09-realsi-eval`、`2026-09-talk-error-analysis`、`2026-09-train-test-horizon-gap`、`data-quality-and-domain-transfer`、`checkpoint-evaluation`、`metricx`、`megatron-swift`，以及 RUN_BOARD。旧 Wiki 中“仍未 matched”“所有系统都训练 12,400”“每个指标都打平”等表述，与后续原始数据冲突时，以明确版本和原始数据为准。
