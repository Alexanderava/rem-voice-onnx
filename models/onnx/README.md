# 蕾姆音色 · GPT-SoVITS v2 ONNX 语音包（完整精度）

> 导出时间：2026-12-07 · 源权重：`01_训练后权重_正式用/rem.ckpt` + `s2G_rem.pth`
> 精度：**FP32 全精度，未做任何量化**，可直接用 onnxruntime 在 CPU 上推理。

## 包内文件

| 文件 | 作用 | 大小 |
|---|---|---|
| `rem_t2s_encoder.onnx` | GPT 文本编码器（输入文本/参考音素 + BERT + HuBERT 特征） | 11 MB |
| `rem_t2s_fsdec.onnx` | GPT 一阶段解码器 | 293 MB |
| `rem_t2s_sdec.onnx` | GPT 二阶段自回归解码器（逐 token 循环） | 293 MB |
| `rem_vits.onnx` | SoVITS 声码器（语义 token → 波形） | 155 MB |
| `config.json` | 模型配置：采样率 32000、音素表 732 项、层数 24、维度 512 | 11 KB |
| `ref_rem_06.wav` / `【默认】….wav` | 推理用参考音频（提示音） | 305 KB / 545 KB |
| `infer_onnx.py` | 可直接运行的 CPU 推理示例 | 5.4 KB |
| `验证合成.wav` | 导出后实跑生成的样例（中文句子，2.64 秒） | 528 KB |

合计约 **752 MB**（ONNX 四件套）。

## 一键试听

安装好依赖后（见仓库根目录 README），从仓库根目录运行：

```bash
python models/onnx/infer_onnx.py
```

会重新合成 `验证合成.wav`。想换文本，改脚本里的 `TARGET_TEXT_ZH`；想换参考音，改 `REF_WAV` 并同步修改 `PROMPT_TEXT_JA`（必须与参考音内容一致）。

> 本 ONNX 包最初由蕾姆导出，官方四件套不含 BERT / HuBERT 的转换，因此这两个前端仍以 PyTorch 运行，音色生成链路（GPT + SoVITS）已完全 ONNX 化。详见仓库根目录 README。

## 四个 ONNX 的输入输出

| 模型 | 输入 | 输出 |
|---|---|---|
| encoder | `ref_seq[1,N]`、`text_seq[1,M]`、`ref_bert[N,1024]`、`text_bert[M,1024]`、`ssl_content[1,768,T]`（int64 / float32） | `x[1,L,512]`、`prompts[1,P]` |
| fsdec | `x`、`prompts` | `y`、`k`、`v`、`y_emb`、`x_example` |
| sdec | `iy`、`ik`、`iv`、`iy_emb`、`ix_example` | `y`、`k`、`v`、`y_emb`、`logits`、`samples` |
| vits | `text_seq[1,M]`、`pred_semantic[1,1,K]`、`ref_audio[1,L]`（32 kHz） | `audio[采样点]`（float32） |

sdec 需要逐 token 循环，遇到 EOS（1024）或 `y` 长度超过 `prompts` 后停止；最后一位置零后取尾部 K 个 token 送入 vits。

## 精度与范围说明

- 四个 ONNX 均为官方 `onnx_export.py` 以 opset 16/17 导出的 **FP32 图**，无量化、无半精度转换。
- 导出时修复了官方 v2 tag 的两处结构问题：音素表由 v1 的 322 项改为 v2 的 732 项；v2 的 `MelStyleEncoder` 输入维度为 704（不是 1025），且前向时取参考谱的前 704 维。修复只影响导出源码，不改变权重数值。
- 官方四件套**不包含**中文 BERT 与中文 HuBERT。这两个前端仍在 `infer_onnx.py` 里以 PyTorch 运行（复用 `04_通用底模/`）。音色生成链路（GPT + SoVITS）已完全 ONNX 化。
- 中文多音字前端的 G2PW 模型官方下载地址已失效（404），脚本回退到 pypinyin；这只影响拼音标注，不影响 ONNX 声学模型精度。
- ONNX 版把 `top_k` / `top_p` / `temperature` 固化在导出时的权重配置里，运行时无法动态调整；PyTorch 版可以。
- ONNX 与 PyTorch 在采样实现上有细微差异（社区已知），音色一致但逐样本波形不会完全相同。

## 依赖

推理脚本依赖：`numpy`、`onnxruntime`、`torch`、`torchaudio`、`soundfile`、`transformers`、`librosa`、`cn2an`、`pypinyin`、`jieba_fast`、`pyopenjtalk`、`opencc-python-reimplemented`、`einops`、`rotary_embedding_torch`、`matplotlib`、`ffmpeg-python`。

环境位于 `../.work/.venv`。文本前端源码位于 `../.work/GPT-SoVITS/GPT_SoVITS`（已按 v2 修正），脚本通过绝对路径引用它——若要把语音包单独拷走，需一并带上该源码目录并修改 `infer_onnx.py` 顶部的 `ROOT`。

## 许可

权重来自蕾姆日语语音微调（GPT-SoVITS v2，MIT），底模为 Hugging Face 公开模型。训练素材来自《Re:从零开始的异世界生活》相关游戏/动画音源，版权归原权利方所有；仅供个人研究，请勿商用或二次公开分发。
