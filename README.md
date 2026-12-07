# 蕾姆音色 · GPT-SoVITS v2 模型与 ONNX 语音包

> ⚠️ **使用前必读：本项目仅限个人研究 / 非商用。训练语音素材版权归原权利方所有。详见 [LICENSE](LICENSE)。**

用 GPT-SoVITS v2 在《Re:从零开始的异世界生活》角色「蕾姆 / Rem」的日语语音切片上微调得到的音色模型，随包提供：

- 原始微调权重（GPT `rem.ckpt` + SoVITS `s2G_rem.pth`）
- **ONNX 语音包**：四个 FP32 完整精度 ONNX 图，可用 onnxruntime 纯 CPU 推理
- 推理所需全套底模（BERT / HuBERT / GPT-SoVITS 预训练）
- 参考音频、可直接运行的推理脚本、五段示例语录

---

## 目录结构

```
rem-voice-onnx/
├── README.md                  本文件
├── LICENSE                    研究用途非商用许可与版权声明
├── .gitattributes             Git LFS 规则（大文件）
├── configs/
│   └── tts_infer.yaml         GPT-SoVITS api_v2.py 配置（相对路径示例）
├── models/
│   ├── rem.ckpt               GPT / t2s 权重（148 MB）
│   ├── s2G_rem.pth            SoVITS / vits 权重（202 MB）
│   └── onnx/                  ★ ONNX 语音包（752 MB，FP32 未量化）
│       ├── rem_t2s_encoder.onnx
│       ├── rem_t2s_fsdec.onnx
│       ├── rem_t2s_sdec.onnx
│       ├── rem_vits.onnx
│       ├── config.json        音素表 / 采样率 / 层数等
│       ├── infer_onnx.py      ★ 开箱即用的 CPU 推理脚本
│       ├── 生成蕾姆语录.py     批量合成脚本
│       ├── 验证合成.wav        示例输出
│       └── 蕾姆语录/           五段示例（含日文）
├── pretrained_models/         配套公开底模（1.2 GB）
│   ├── chinese-roberta-wwm-ext-large/
│   ├── chinese-hubert-base/
│   ├── gsv-v2final-pretrained/
│   └── fast_langdetect/
├── reference_audio/           推理提示音（2 条，日文）
│   ├── ref_rem_06.wav
│   └── 【默认】….wav
└── g2p/                       文本前端（从 GPT-SoVITS v2 摘出，已改相对路径）
    ├── text/
    ├── feature_extractor/
    └── utils.py
```

总计约 **2.3 GB**，其中 2.2 GB 为需要通过 Git LFS 追踪的模型二进制。

---

## 快速开始（ONNX，推荐）

### 1. 克隆并拉取 LFS

```bash
git clone <repo-url>
cd rem-voice-onnx
git lfs install && git lfs pull      # 若不拉 LFS，模型文件只有指针文本
```

### 2. 安装依赖

需要 Python 3.10（其他 3.9–3.11 也可能可用）：

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy==1.26.4 scipy torch==2.5.1 torchaudio==2.5.1 \
  transformers==4.44.2 onnxruntime==1.19.2 soundfile librosa \
  cn2an pypinyin jieba_fast pyopenjtalk opencc-python-reimplemented \
  einops rotary_embedding_torch
```

> macOS Apple Silicon 上 `opencc-python-reimplemented` 需用源码编译：
> `pip install --no-cache-dir --no-binary :all: opencc-python-reimplemented`

### 3. 合成

```bash
python models/onnx/infer_onnx.py
# 输出：models/onnx/验证合成.wav
```

改 `infer_onnx.py` 顶部的 `TARGET_TEXT_ZH` 换文本。想换参考音，改 `REF_WAV` 并**同步修改 `PROMPT_TEXT_JA`** 为参考音里说的原话（必须逐字对应，否则音色会飘）。

批量语录：改 `生成蕾姆语录.py` 的 `LINES` 列表，中 / 日文都支持。

---

## 两条合成路线

| 路线 | 依赖 | 速度 | 用途 |
|---|---|---|---|
| **ONNX**（`models/onnx/`） | 只需要 onnxruntime + 文本前端，无需 GPT-SoVITS 本体 | CPU 快，约几秒/句 | 部署、集成、跨平台 |
| **原始 PyTorch 权重**（`models/`） | 需另装 GPT-SoVITS v2 本体，把 `pretrained_models/` 整目录复制到 `GPT_SoVITS/pretrained_models/`，配置见 `configs/tts_infer.yaml` | CPU 慢（载入约 40s） | 重新训练 / 重新导出 / 对照实验 |

### ONNX 推理链

```
文本 ──┬─→ 音素 id (ref_seq / text_seq)
       └─→ BERT 特征 (ref_bert / text_bert)     ┐
参考音 ─┬─→ HuBERT ssl_content                  ├→ t2s_encoder → t2s_fsdec
        └─→ 32 kHz 波形 ref_audio               │        ↓（逐 token 自回归）
                                                │   t2s_sdec（EOS=1024 停止）
                                                │        ↓
                                                └────→ vits → WAV (32 kHz)
```

四张图均为 **FP32、opset 16/17、未量化**。官方 `onnx_export.py` 不含 BERT / HuBERT 的转换，所以这两个前端仍以 PyTorch 运行；音色生成部分（GPT + SoVITS）已全 ONNX 化。

已知限制：
- `top_k` / `top_p` / `temperature` 固化在导出配置里，运行时不可调；
- 中文多音字前端使用 pypinyin（上游 G2PW 模型下载地址已 404），不影响声学模型精度；
- ONNX 与 PyTorch 的采样实现有细微差异，音色一致但逐样本波形不会完全相同。

---

## 权重来源与版本

- 引擎：[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) v2（tag `20240821v2`，MIT）
- 训练数据：1241 条蕾姆日语语音切片；SoVITS 9 epoch + GPT 11 epoch，2026-11-22 完成
- 底模：`gsv-v2final-pretrained`、`chinese-roberta-wwm-ext-large`、`chinese-hubert-base`、`fast_langdetect`（Hugging Face 公开模型，各自许可见原发布方）
- ONNX 导出时用官方脚本，另修复了 v2 tag 的两处结构问题：音素表改用 v2 的 732 项；v2 的 `MelStyleEncoder` 输入维度为 704（非 1025），前向时取参考谱前 704 维。`g2p/` 内前端为修正后的版本。

---

## 法律与伦理

训练语音素材来自《Re:从零开始的异世界生活》相关游戏 / 动画音源，**版权归原权利方所有**。本项目不主张对角色声音的任何权利，仅供个人学习与研究。禁止商用、冒充官方发声、欺诈骚扰、二次分发角色语音。若权利方提出异议，将配合下架。完整条款见 [LICENSE](LICENSE)。
