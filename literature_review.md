# 音乐 AI 研究方向文献整理

> **维护者**：你的名字  
> **最后更新**：2026-04-27  
> **研究主题**：基于 Transformer/注意力机制的音乐模型、多轨 Tokenization、扩散模型 + 音乐、VLA + 音频、世界模型

---

## 目录

1. [音乐 Transformer 核心模型](#1-音乐-transformer-核心模型)
2. [Tokenization 方法全集](#2-tokenization-方法全集)
3. [多轨/多线程音乐生成](#3-多轨多线程音乐生成)
4. [扩散模型 × 音乐](#4-扩散模型--音乐)
5. [音乐理解与评估](#5-音乐理解与评估)
6. [VLA + 音频](#6-vla--音频)
7. [世界模型](#7-世界模型)
8. [数据集](#8-数据集)
9. [工具与代码库](#9-工具与代码库)
10. [待读优先级排序](#10-待读优先级排序)

---

## 1. 音乐 Transformer 核心模型

### 1.1 符号域生成

| # | 论文 | 年份 | Venue | 核心贡献 | 阅读状态 |
|---|------|------|-------|----------|:---:|
| 1 | **Music Transformer: Generating Music with Long-Term Structure** | 2019 | **ICLR** (Poster) | Relative Position Attention；生成长达一分钟的结构化音乐 | ⬜ |
| 2 | **Pop Music Transformer: Beat-based Modeling and Generation** | 2020 | **ACM MM** | REMI 编码；引入节拍/小节结构 token | ⬜ |
| 3 | **Compound Word Transformer: Learning to Compose Full-Song Music** | 2021 | **AAAI** | 复合词 token；并行预测多个字段，序列长度压缩 5 倍 | ⬜ |
| 4 | **Whole-Song Hierarchical Generation Using Cascaded Diffusion** | 2024 | **ICLR** | 层次化级联扩散；生成完整流行歌（有 verse-chorus 结构） | ⬜ |

**关键作者**：Cheng-Zhi Anna Huang, Yi-Hsuan Yang, Wen-Yi Hsiao

### 1.2 音频域生成

| # | 论文 | 年份 | Venue | 核心贡献 | 阅读状态 |
|---|------|------|-------|----------|:---:|
| 5 | Jukebox: A Generative Model for Music | 2020 | arXiv (OpenAI) | VQ-VAE + Sparse Transformer；原始波形生成（含人声） | ⬜ |
| 6 | MusicLM: Generating Music From Text | 2023 | arXiv (Google) | 分层 Transformer；文本→音乐；MuLan 语义对齐 | ⬜ |
| 7 | **MusicGen: Simple and Controllable Music Generation** | 2023 | **NeurIPS** (Poster) | 单阶段 Transformer LM + EnCodec token interleaving | ⬜ |
| 8 | **AudioLDM: Text-to-Audio Generation with Latent Diffusion** | 2023 | **ICML** | Latent Diffusion + CLAP embedding；文本→音频 | ⬜ |
| 9 | Stable Audio / Stable Audio 2 | 2024 | arXiv (Stability AI) | DiT 架构；高质量长时音乐生成 | ⬜ |
| 10 | MusicRL | 2024 | **ICML** | RLHF 微调 MusicLM；人类偏好对齐 | ⬜ |

**关键作者**：Jade Copet (Meta), Andrea Agostinelli (Google), Haohe Liu

### 1.3 符号音乐理解

| # | 论文 | 年份 | Venue | 核心贡献 | 阅读状态 |
|---|------|------|-------|----------|:---:|
| 11 | **MusicBERT: Symbolic Music Understanding with Large-Scale Pre-Training** | 2021 | **ACL Findings** | OctupleMIDI 编码；bar-level masking 预训练 | ⬜ |
| 12 | MERT: Acoustic Music Understanding Model | 2024 | **ICLR** | 多 teacher 自监督；声学+音乐联合建模 | ⬜ |
| 13 | MuseNet | 2019 | OpenAI Blog | GPT-2 架构+Sparse Attention；多乐器多风格 | ⬜ |

---

## 2. Tokenization 方法全集

### 2.1 符号域 Tokenization

| 方法 | 出处 | 核心思想 | 序列长度 | 多轨支持 | 结构感知 |
|------|------|----------|:---:|:---:|:---:|
| MIDI-Like | Oore 2020 / Music Transformer (ICLR 2019) | MIDI 事件线性流：NOTE_ON, TIME_SHIFT, VELOCITY... | 长 (1000-3000/min) | ❌ | ❌ |
| **REMI** | Pop Music Transformer (ACM MM 2020) | 引入 Bar/Position/Chord；显式节奏结构 | 中 | ❌ | ✅ |
| REMI+ | FIGARO (ICLR 2023) | REMI + Program token；多乐器 | 中 | ✅ | ✅ |
| **Compound Word** | AAAl 2021 | 多字段打包成一个 token；并行预测 | 短 (1/5) | 可扩展 | ✅ |
| **OctupleMIDI** | MusicBERT (ACL 2021) | 8 元组：(time_sig, tempo, bar, pos, inst, pitch, dur, vel) | 短 | ✅✅ | ✅ |
| **MMT tuple** | ICASSP 2023 | 6 元组简化版；多轨 SOTA 基线 | 短 | ✅✅ | ✅ |
| MMM (block) | arXiv 2020 | 轨道块：\[TRACK_START\]...\[TRACK_END\] | 长 | ✅ (灵活) | 中 |
| Bar-Patch | ISMIR 2024 | 整小节 = 一个 patch（类比 ViT） | 极短 | ✅ | ✅✅ |
| ABC notation | ISMIR 2023+ | 文本化乐谱；可直接复用 LLM | 中 | 弱 | 中 |

### 2.2 音频域 Tokenization

| 方法 | 出处 | 帧率 | 离散？ | 代表模型 |
|------|------|:---:|:---:|------|
| Mel-Spectrogram | 经典方法 | 连续 | ❌ | AudioLDM |
| **SoundStream** (RVQ) | IEEE TASLP 2022 (Google) | 75 Hz | ✅ | AudioLM |
| **EnCodec** (RVQ) | arXiv 2022 (Meta) | 50-75 Hz | ✅ | **MusicGen** |
| **DAC** (RVQGAN) | **NeurIPS 2023** (Descript) | 可调 | ✅ | 新模型首选 |
| HuBERT k-means | TASLP 2023 | 25 Hz | ✅ | AudioLM (语义层) |
| MuLan | **ISMIR 2022** (Google) | - | embedding | MusicLM |
| CLAP | **ICASSP 2023** (LAION) | - | embedding | AudioLDM |

### 2.3 关键工具

**MidiTok** (Fradet et al., ISMIR LBD)
> 开源 Python 库，一行代码切换 REMI / CP / MMM / OctupleMIDI / ABC  
> GitHub: `Natooz/MidiTok`

---

## 3. 多轨/多线程音乐生成

### 3.1 核心论文

| # | 论文 | 年份 | Venue | 核心贡献 | 阅读状态 |
|---|------|------|-------|----------|:---:|
| 14 | **MMM: Multi-Track Music Machine** | 2020 | arXiv | 轨道块状 token；灵活的轨道级/小节级 inpainting | ⬜ |
| 15 | **Multitrack Music Transformer (MMT)** | 2023 | **ICASSP** | 高效多轨 tokenization (6 元组)；当前 SOTA 基线 | ⬜ |
| 16 | **ViTex: Visual Texture Control for Multi-Track Symbolic Music** | 2024 | IEEE/arXiv | 离散扩散 + 多轨 + 视觉纹理控制 | ⬜ |
| 17 | Hybrid Learning Module Transformer for Multitrack Music | 2024 | IEEE 期刊 | 双塔架构：轨内 attention + 轨间 attention | ⬜ |
| 18 | MetaScore Dataset | 2024 | **ISMIR** | 963K 多轨 + 元数据标注 | ⬜ |

### 3.2 三大流派

| 流派 | 代表 | 核心思想 |
|------|------|---------|
| **时间交织** | MuseNet, MMM | 按时间顺序把所有轨道混成一条流 |
| **扁平多元组** | MMT, OctupleMIDI | 每个 token 显式包含轨道信息，序列短 |
| **分层/双塔** | Hybrid Module, Whole-Song | 显式区分轨内 attention 和轨间 attention |

### 3.3 交响乐方向（蓝海）

- 现有多轨工作基本在 **4-8 轨**（流行/爵士）
- 交响乐 **20+ 轨** + 声部组织（弦乐/木管/铜管/打击）近乎空白
- 完全可做方向：交响乐专用 tokenization / 声部组分层 / 配器生成

---

## 4. 扩散模型 × 音乐

### 4.1 关键概念

**扩散模型的两条路线**：

- **离散扩散 (Discrete Diffusion)**：把 token 随机替换成 \[MASK\] 或其他 token → 逐步修复
  - 代表：D3PM (NeurIPS 2021)
- **连续隐空间扩散 (Continuous Latent Diffusion)**：token → 连续 embedding → 标准 diffusion
  - 代表：Diffusion-LM (NeurIPS 2022), Whole-Song (ICLR 2024)

### 4.2 核心论文

| # | 论文 | 年份 | Venue | 核心贡献 | 阅读状态 |
|---|------|------|-------|----------|:---:|
| 19 | D3PM: Discrete Denoising Diffusion Probabilistic Models | 2021 | **NeurIPS** | 离散扩散理论框架 | ⬜ |
| 20 | Diffusion-LM: Controllable Text Generation | 2022 | **NeurIPS** | 连续隐空间做扩散 → 解码回 token | ⬜ |
| 21 | **Discrete Diffusion for Symbolic Music** | 2023 | **IJCAI** | D3PM 用于复调符号音乐生成 | ⬜ |
| 22 | **Whole-Song Hierarchical Generation** | 2024 | **ICLR** | 级联扩散 + 分层音乐结构 | ⬜ |
| 23 | ViTex | 2024 | IEEE/arXiv | 离散扩散 + 多轨 + 纹理控制 | ⬜ |
| 24 | DiT: Diffusion Transformer | 2023 | **ICCV** | Transformer 替代 U-Net 做扩散 | ⬜ |
| 25 | DDPM: Denoising Diffusion Probabilistic Models | 2020 | **NeurIPS** | 扩散模型鼻祖 | ⬜ |

### 4.3 扩散 + 多轨的创新空间

| 创新方向 | 说明 | 难度 |
|---------|------|:---:|
| **交响乐/大编制专属** | 多声部组 + 扩散生成（20+ 乐器） | 🟡 |
| **扩散友好 tokenization** | 现有 token 为 AR 设计，需为 diffusion 重新设计 | 🟡 |
| **跨轨道一致性约束** | 在去熵过程中显式保持和声/节奏一致性 | 🟢 |
| **Audio-Symbolic 联合扩散** | 同时生成 MIDI + audio | 🔴 |
| **Flow Matching** | 音乐领域几乎无人用 FM 做多轨 | 🟢 |
| **可控性 + 局部编辑** | 声部级 inpainting、风格迁移 | 🟢 |

---

## 5. 音乐理解与评估

### 5.1 模型

| # | 论文 | 年份 | Venue | 核心 | 阅读状态 |
|---|------|------|-------|------|:---:|
| 11 | MusicBERT | 2021 | **ACL** | 符号音乐预训练 | ⬜ |
| 12 | MERT | 2024 | **ICLR** | 音频自监督 SOTA | ⬜ |
| 26 | MT3: Multi-Task Music Transcription | 2022 | **ICLR** | 多乐器转录 | ⬜ |

### 5.2 评估指标

- **FAD** (Fréchet Audio Distance)：音频版 FID
- **CLAP score**：文本-音频对齐度
- **MOS** (Mean Opinion Score)：人工打分
- 评估目前是大痛点——没有公认的统一指标
- **可做的方向**：提出更好的音乐评估 benchmark

---

## 6. VLA + 音频

### 6.1 术语对应

| 术语 | 全称 | 模态 |
|------|------|------|
| VLM | Vision-Language Model | 视觉 + 语言 |
| VLA | Vision-Language-Action | 视觉 + 语言 → 动作 |
| **VSLA** | **Vision-Sound-Language-Action** | 视觉 + 声音 + 语言 → 动作 |
| MLA | Multisensory Language-Action | 多感官 + 语言 → 动作 |
| Audio-VLA | VLA + Contact Audio | 视觉 + 接触音频 + 语言 → 动作 |

### 6.2 核心论文

| # | 论文 | 年份 | 状态 | 核心 | 阅读状态 |
|---|------|------|------|------|:---:|
| 27 | **HEAR: Towards Vision-Sound-Language-Action** | 2025 | arXiv (上交+剑桥) | 首次提出 VSLA；因果音频记忆；时间对齐 | ⬜ |
| 28 | **Audio-VLA: Adding Contact Audio to VLA** | 2025 | arXiv | 接触音频辅助精细操作 | ⬜ |
| 29 | **MLA: Multisensory Language-Action Model** | 2025 | arXiv | 视觉+3D点云+触觉统一对齐 | ⬜ |
| 30 | VLA Survey | 2025 | arXiv | VLA 系统综述 | ⬜ |

### 6.3 仍有空间的方向

- 🎵 **音乐驱动的具身智能**（Music-Driven Embodied AI）— 几乎无人做
- 🎯 环境音频 + 导航
- 🎧 生成式 VSLA（Action → Audio）
- 📊 VSLA Benchmark / 数据集

---

## 7. 世界模型

### 7.1 三大流派

| 流派 | 代表 | 哲学 | 代表会议 |
|------|------|------|---------|
| **生成式视频** | Sora, Genie, Cosmos | "生成即理解" | OpenAI, DeepMind, NVIDIA |
| **潜空间预测** | V-JEPA, I-JEPA | "理解 > 生成" | Meta (LeCun) |
| **RL 世界模型** | DreamerV3, MuZero | "行动需要预测" | DeepMind |

### 7.2 核心论文

| # | 论文 | 年份 | Venue | 核心 | 阅读状态 |
|---|------|------|-------|------|:---:|
| 31 | **World Models** (Ha & Schmidhuber) | 2018 | **NeurIPS** | VAE + MDN-RNN + Controller；里程碑 | ⬜ |
| 32 | **DreamerV3: Mastering Diverse Control Tasks** | 2025 | **Nature** | 单一配置通关 150+ 任务；Minecraft 钻石收集 | ⬜ |
| 33 | A Path Towards Autonomous Machine Intelligence | 2022 | 白皮书 | LeCun 的 JEPA 哲学 | ⬜ |
| 34 | Genie: Generative Interactive Environments | 2024 | **ICML** | 从无标注视频学可交互世界；Latent Action Model | ⬜ |
| 35 | V-JEPA | 2024 | **CVPR** | 联合嵌入预测架构；非生成式世界模型 | ⬜ |
| 36 | Sora Technical Report | 2024 | OpenAI | DiT + spacetime patches；视频即世界模拟 | ⬜ |
| 37 | MuZero | 2020 | **Nature** | 无游戏规则的隐式动力学 + MCTS | ⬜ |
| 38 | Cosmos (NVIDIA) | 2025 | arXiv | 首个物理世界大规模视频模型（开源） | ⬜ |
| 39 | UniSim | 2024 | **ICLR** (Outstanding) | 统一模拟环境 | ⬜ |

### 7.3 🎯 交叉蓝海：音频增强的世界模型

- 现有世界模型全是**纯视觉**
- 真实世界 = 视觉 + 声音**因果耦合**
- 💡 研究方向：
  - Audio-conditioned video world model
  - Audio-visual joint predictive model
  - Sound-causal reasoning
  - Music-as-world-dynamics

---

## 8. 数据集

### 8.1 符号音乐（MIDI）

| 数据集 | 规模 | 类型 | 许可 | 关键特征 |
|--------|------|------|------|---------|
| **MAESTRO v3** | ~200h | 钢琴演奏 | CC BY-NC-SA 4.0 | 精准 MIDI-Audio 对齐 |
| **Lakh MIDI (LMD)** | 176,581 首 | 多风格 | CC BY 4.0 | 45k 与 Million Song Dataset 匹配 |
| **GiantMIDI-Piano** | 10,855 首 | 古典钢琴 | CC BY 4.0 | 从音频转录 |
| **POP909** | 909 首 | 流行钢琴 | MIT | 旋律+伴奏分轨 |
| **ASAP** | 222 首 | 古典乐 | 学术 | 演奏-乐谱对齐 |
| **MetaMIDI (MMD)** | 436k | 多风格 | CC BY 4.0 | 丰富元数据 |
| **MetaScore** | 963k | 多轨 | ISMIR 2024 | 元数据+文本标注 |

### 8.2 音频

| 数据集 | 规模 | 用途 | 许可 |
|--------|------|------|------|
| **FMA** | 106k 曲，917 流派 | 分类/MIR | CC |
| **MTG-Jamendo** | 55k 曲，195 标签 | 多标签分类 | CC |
| **MusicCaps** | 5.5k 片段+人工字幕 | 文本-音乐评估 | CC BY-SA |
| Song Describer | 1.1k 片段+多字幕 | 文本-音乐评估 | CC BY |
| **Slakh2100** | 2100 首多轨合成 | 音源分离 | CC BY |
| **MUSDB18-HQ** | 150 首多轨 | 音源分离 | 学术 |
| **NSynth** | 306k 单音符 | 音色/合成 | CC BY |

### 8.3 ⚠️ 版权注意

- 大量商业/主流音乐没有合法开源数据
- MusicLM、MusicGen 在**私有数据**上训练
- 自建数据集需考虑**版权合规**
- 建议关注：CC 许可、公有领域、MuseScore 等来源

---

## 9. 工具与代码库

| 工具 | 用途 | 链接 |
|------|------|------|
| **MidiTok** | 符号音乐 tokenization 大全库 | `github.com/Natooz/MidiTok` |
| **EnCodec** | Meta 音频编解码器 | `github.com/facebookresearch/audiocraft` |
| **DAC** | Descript 高保真音频 Codec | `github.com/descriptinc/descript-audio-codec` |
| **Audiocraft** | MusicGen + AudioGen 代码 | `github.com/facebookresearch/audiocraft` |
| **MERT** | 音乐理解预训练模型 | `github.com/yizhilll/MERT` |
| **MMT** | 多轨音乐 Transformer | `github.com/salu133445/mmt` |
| **HEAR** | VSLA 框架 | `github.com/IRMVLab/HEAR` |
| **DreamerV3** | RL 世界模型 | `github.com/danijar/dreamerv3` |
| **Awesome-VLA-Robotics** | VLA 论文汇总 | `github.com/Jiaaqiliu/Awesome-VLA-Robotics` |

---

## 10. 待读优先级排序

### 🔴 第一梯队（本周必读）

| 优先级 | 论文 | 理由 |
|:---:|------|------|
| ⭐⭐⭐ | **Music Transformer** (ICLR 2019) | 音乐 Transformer 开山之作 |
| ⭐⭐⭐ | **Compound Word Transformer** (AAAI 2021) | 理解 token 效率 |
| ⭐⭐⭐ | **MMT** (ICASSP 2023) | 多轨 SOTA 基线 |
| ⭐⭐⭐ | **Whole-Song** (ICLR 2024) | 扩散+多轨+分层 |

### 🟡 第二梯队（两周内）

| 优先级 | 论文 | 理由 |
|:---:|------|------|
| ⭐⭐ | Pop Music Transformer (ACM MM 2020) | REMI 编码 |
| ⭐⭐ | MusicBERT (ACL 2021) | OctupleMIDI |
| ⭐⭐ | MusicGen (NeurIPS 2023) | 音频生成范式 |
| ⭐⭐ | D3PM (NeurIPS 2021) | 离散扩散理论 |
| ⭐⭐ | HEAR (2025) | VSLA 范式 |
| ⭐⭐ | DreamerV3 (Nature 2025) | 世界模型 |

### 🟢 第三梯队（长期跟踪）

| 优先级 | 论文 | 理由 |
|:---:|------|------|
| ⭐ | AudioLDM / MERT / MusicLM | 音频域补充 |
| ⭐ | MLA / Audio-VLA | VLA+多感官 |
| ⭐ | Genie / V-JEPA | 世界模型不同流派 |
| ⭐ | MetaScore | 最新数据集 |

---

## 附录：研究线路图（你的独特路径）

```
音乐模型 (Music Transformer)
      ↓
多线程 Tokenization (多轨/并发)
      ↓
扩散模型 × 音乐 (生成式)
      ↓
VLA + 音频 (具身+听觉)
      ↓
世界模型 (内在模拟)
      ↓
═══════════════════════════
   你的独特交叉点
   🎵 音乐 + 🤖 具身 + 🌍 世界模型
   = 音频增强的世界模型
   (几乎无人系统做过)
═══════════════════════════
```

---

> **格式说明**：`**加粗**` = 顶会/顶刊正式发表；`⬜` = 未读；`✅` = 已读  
> 更新方式：读完论文后在相应行标注 `✅` 和简要笔记（建议在下方添加"笔记"列）
