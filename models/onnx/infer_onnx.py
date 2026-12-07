"""Rem GPT-SoVITS v2 ONNX bundle -- CPU inference demo (FP32, no quantization).

Run from anywhere:
    python models/onnx/infer_onnx.py

All paths resolve relative to this file, so a fresh clone works as-is.
Writes 验证合成.wav next to this script.
"""

import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForMaskedLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))                 # models/onnx
ROOT = os.path.dirname(os.path.dirname(HERE))                     # repo root
FRONTEND = os.path.join(ROOT, "g2p")
sys.path.insert(0, FRONTEND)

from feature_extractor import cnhubert  # noqa: E402
from text import cleaned_text_to_sequence  # noqa: E402
from text.cleaner import clean_text  # noqa: E402

BUNDLE = HERE
REF_WAV = os.path.join(ROOT, "reference_audio", "ref_rem_06.wav")
BERT_PATH = os.path.join(ROOT, "pretrained_models", "chinese-roberta-wwm-ext-large")
OUT_WAV = os.path.join(BUNDLE, "验证合成.wav")

PROMPT_TEXT_JA = "ロズワール様の公務に同行する時や、屋敷での仕事では問題ありません。"
TARGET_TEXT_ZH = "二二君，欢迎回来，蕾姆一直在这里等你哦。"
EOS = 1024
SAMPLE_RATE = 32000
MAX_LEN = 1500
EARLY_STOP = 50 * 54

cnhubert.cnhubert_base_path = os.path.join(
    ROOT, "pretrained_models", "chinese-hubert-base"
)
PROVIDERS = ["CPUExecutionProvider"]


def build_text_inputs():
    ref_phones, _, _ = clean_text(PROMPT_TEXT_JA, "ja", "v2")
    target_phones, word2ph, norm_text = clean_text(TARGET_TEXT_ZH, "zh", "v2")
    ref_seq = np.asarray([cleaned_text_to_sequence(ref_phones, "v2")], dtype=np.int64)
    text_seq = np.asarray([cleaned_text_to_sequence(target_phones, "v2")], dtype=np.int64)

    # Japanese prompt: v2 frontend uses all-zero BERT features for non-Chinese.
    ref_bert = np.zeros((ref_seq.shape[1], 1024), dtype=np.float32)

    tokenizer = AutoTokenizer.from_pretrained(BERT_PATH, local_files_only=True)
    bert_model = AutoModelForMaskedLM.from_pretrained(BERT_PATH, local_files_only=True)
    bert_model.eval()
    with torch.no_grad():
        inputs = tokenizer(norm_text, return_tensors="pt")
        out = bert_model(**inputs, output_hidden_states=True)
        res = torch.cat(out["hidden_states"][-3:-2], -1)[0].cpu()[1:-1]
    pieces = [res[i].repeat(word2ph[i], 1) for i in range(len(word2ph))]
    text_bert = torch.cat(pieces, dim=0).numpy().astype(np.float32)  # [M, 1024]

    print(f"ref_seq={ref_seq.shape}, text_seq={text_seq.shape}, "
          f"ref_bert={ref_bert.shape}, text_bert={text_bert.shape}")
    return ref_seq, text_seq, ref_bert, text_bert


def build_audio_inputs():
    wav, sr = sf.read(REF_WAV, dtype="float32")
    if wav.ndim > 1:
        wav = wav[:, 0]
    wav_tensor = torch.from_numpy(wav)
    wav16k = torchaudio.functional.resample(wav_tensor, sr, 16000)
    wav16k = torch.cat([wav16k, torch.zeros(int(16000 * 0.3))])

    hubert = cnhubert.get_model()
    with torch.no_grad():
        ssl = hubert.model(wav16k.unsqueeze(0))["last_hidden_state"].transpose(1, 2)
    ssl_content = ssl.float().numpy().astype(np.float32)

    if sr != SAMPLE_RATE:
        ref_audio = torchaudio.functional.resample(wav_tensor, sr, SAMPLE_RATE).numpy()
    else:
        ref_audio = wav
    ref_audio = np.asarray(ref_audio[None, :], dtype=np.float32)
    print(f"ssl_content={ssl_content.shape}, ref_audio={ref_audio.shape}")
    return ssl_content, ref_audio


def run_onnx(ref_seq, text_seq, ref_bert, text_bert, ssl_content, ref_audio):
    def load(name):
        return ort.InferenceSession(os.path.join(BUNDLE, name), providers=PROVIDERS)

    enc = load("rem_t2s_encoder.onnx")
    fsdec = load("rem_t2s_fsdec.onnx")
    sdec = load("rem_t2s_sdec.onnx")
    vits = load("rem_vits.onnx")

    x, prompts = enc.run(
        ["x", "prompts"],
        {
            "ref_seq": ref_seq, "text_seq": text_seq,
            "ref_bert": ref_bert, "text_bert": text_bert,
            "ssl_content": ssl_content,
        },
    )
    y, k, v, y_emb, x_example = fsdec.run(
        ["y", "k", "v", "y_emb", "x_example"], {"x": x, "prompts": prompts}
    )
    idx = 0
    for idx in range(1, MAX_LEN):
        y, k, v, y_emb, logits, samples = sdec.run(
            ["y", "k", "v", "y_emb", "logits", "samples"],
            {"iy": y, "ik": k, "iv": v, "iy_emb": y_emb, "ix_example": x_example},
        )
        if int(np.argmax(logits, axis=-1).reshape(-1)[-1]) == EOS:
            break
        if int(samples.reshape(-1)[-1]) == EOS:
            break
        if y.shape[1] - prompts.shape[1] > EARLY_STOP:
            break
    y[0, -1] = 0
    pred_semantic = np.expand_dims(np.ascontiguousarray(y[:, -idx:]), 0)
    print(f"sdec steps={idx}, pred_semantic={pred_semantic.shape}")

    audio = vits.run(
        ["audio"],
        {"text_seq": text_seq, "pred_semantic": pred_semantic, "ref_audio": ref_audio},
    )[0]
    print(f"vits: audio={audio.shape}, peak={np.abs(audio).max():.4f}")
    return audio


if __name__ == "__main__":
    ref_seq, text_seq, ref_bert, text_bert = build_text_inputs()
    ssl_content, ref_audio = build_audio_inputs()
    audio = run_onnx(ref_seq, text_seq, ref_bert, text_bert, ssl_content, ref_audio)
    sf.write(OUT_WAV, audio, SAMPLE_RATE)
    print(f"Wrote {OUT_WAV}")
