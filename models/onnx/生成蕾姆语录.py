"""用蕾姆 ONNX 语音包批量生成语录 WAV（FP32，CPU 推理）。"""

import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForMaskedLM, AutoTokenizer

BUNDLE = os.path.dirname(os.path.abspath(__file__))              # models/onnx
ROOT = os.path.dirname(os.path.dirname(BUNDLE))                  # repo root
sys.path.insert(0, os.path.join(ROOT, "g2p"))

from feature_extractor import cnhubert  # noqa: E402
from text import cleaned_text_to_sequence  # noqa: E402
from text.cleaner import clean_text  # noqa: E402

OUT_DIR = os.path.join(BUNDLE, "蕾姆语录")
REF_WAV = os.path.join(ROOT, "reference_audio", "ref_rem_06.wav")
BERT_PATH = os.path.join(ROOT, "pretrained_models", "chinese-roberta-wwm-ext-large")

PROMPT_TEXT_JA = "ロズワール様の公務に同行する時や、屋敷での仕事では問題ありません。"

LINES = [
    ("01_欢迎回来", "二二君，欢迎回来，蕾姆一直在这里等你哦。", "zh"),
    ("02_罪人", "如果喜欢二二君是一种罪，那蕾姆宁愿做个罪人。", "zh"),
    ("03_专属", "从今天开始，蕾姆就是二二君一个人的蕾姆了。", "zh"),
    ("04_陪伴", "不管发生什么，蕾姆都会陪在二二君身边。", "zh"),
    ("05_大好き", "レムは、二二くんが大好きです！", "ja"),
]

EOS = 1024
SAMPLE_RATE = 32000
MAX_LEN = 1500
EARLY_STOP = 50 * 54

cnhubert.cnhubert_base_path = os.path.join(
    ROOT, "pretrained_models", "chinese-hubert-base"
)
PROVIDERS = ["CPUExecutionProvider"]


def build_text_bundle(text, lang, tokenizer, bert_model):
    phones, word2ph, norm_text = clean_text(text, lang, "v2")
    seq = np.asarray([cleaned_text_to_sequence(phones, "v2")], dtype=np.int64)
    if lang == "zh":
        with torch.no_grad():
            inputs = tokenizer(norm_text, return_tensors="pt")
            out = bert_model(**inputs, output_hidden_states=True)
            res = torch.cat(out["hidden_states"][-3:-2], -1)[0].cpu()[1:-1]
        pieces = [res[i].repeat(word2ph[i], 1) for i in range(len(word2ph))]
        bert = torch.cat(pieces, dim=0).numpy().astype(np.float32)
    else:
        bert = np.zeros((seq.shape[1], 1024), dtype=np.float32)
    return seq, bert


def build_prompt():
    phones, _, _ = clean_text(PROMPT_TEXT_JA, "ja", "v2")
    ref_seq = np.asarray([cleaned_text_to_sequence(phones, "v2")], dtype=np.int64)
    ref_bert = np.zeros((ref_seq.shape[1], 1024), dtype=np.float32)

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
    return ref_seq, ref_bert, ssl_content, ref_audio


def synthesize(enc, fsdec, sdec, vits, ref_seq, ref_bert, ssl_content, ref_audio, text_seq, text_bert):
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
    return vits.run(
        ["audio"],
        {"text_seq": text_seq, "pred_semantic": pred_semantic, "ref_audio": ref_audio},
    )[0]


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(BERT_PATH, local_files_only=True)
    bert_model = AutoModelForMaskedLM.from_pretrained(BERT_PATH, local_files_only=True)
    bert_model.eval()

    ref_seq, ref_bert, ssl_content, ref_audio = build_prompt()
    enc = ort.InferenceSession(os.path.join(BUNDLE, "rem_t2s_encoder.onnx"), providers=PROVIDERS)
    fsdec = ort.InferenceSession(os.path.join(BUNDLE, "rem_t2s_fsdec.onnx"), providers=PROVIDERS)
    sdec = ort.InferenceSession(os.path.join(BUNDLE, "rem_t2s_sdec.onnx"), providers=PROVIDERS)
    vits = ort.InferenceSession(os.path.join(BUNDLE, "rem_vits.onnx"), providers=PROVIDERS)

    for name, text, lang in LINES:
        text_seq, text_bert = build_text_bundle(text, lang, tokenizer, bert_model)
        audio = synthesize(enc, fsdec, sdec, vits, ref_seq, ref_bert,
                           ssl_content, ref_audio, text_seq, text_bert)
        out = os.path.join(OUT_DIR, f"{name}.wav")
        sf.write(out, audio, SAMPLE_RATE)
        print(f"{name}: {text} -> {len(audio)/SAMPLE_RATE:.2f}s, peak={np.abs(audio).max():.3f} -> {out}")
