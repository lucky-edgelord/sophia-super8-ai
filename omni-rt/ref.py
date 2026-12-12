# Reference run of Mini-Omni2 (PyTorch, CPU, greedy). Dumps inputs, features and every token so the
# Rust port can be checked token for token.   python3 ref.py <audio.wav> [image.jpg] <out_prefix> [max_steps]
import sys, time, json, numpy as np, torch
sys.path.insert(0, "/home/claude/omni/code")
import inference as inf
from inference import load_model, load_audio, get_input_ids_whisper_ATBatch, padded_text_vocabsize, text_vocabsize
from inference_vision import get_input_ids_ImageQA_ATBatch, load_clip_model
from litgpt.generate.base import next_token_image_batch
from utils.snac_utils import layershift, reconscruct_snac, reconstruct_tensors
import soundfile as sf
from PIL import Image

torch.set_num_threads(2)
args = sys.argv[1:]
audio_path = args[0]
image_path = args[1] if len(args) > 2 and args[1].lower().endswith((".jpg", ".jpeg", ".png")) else None
out = args[2] if image_path else args[1]
max_steps = int(args[-1]) if args[-1].isdigit() else 400
ck = "/home/claude/omni/ckpt"

t = time.time()
fabric, model, tok, snac, whisper_m = load_model(ck, "cpu")
print("loaded", round(time.time() - t, 1), "s")
import os, torch.nn.functional as F
if os.environ.get("TRUNC"):
    enc = whisper_m.encoder
    def embed_trunc(mel):
        n = int(os.environ["TRUNC_FRAMES"])          # mel frames actually used (even)
        x = F.gelu(enc.conv1(mel[:, :, :n])); x = F.gelu(enc.conv2(x)).permute(0, 2, 1)
        x = (x + enc.positional_embedding[: x.shape[1]]).to(x.dtype)
        for b in enc.blocks: x = b(x)
        return enc.ln_post(x)
    whisper_m.embed_audio = embed_trunc

with torch.inference_mode():
    mel, leng = load_audio(audio_path)
    if image_path:
        clipm, prep = load_clip_model(ck, "cpu")
        audio_feature, input_ids = get_input_ids_ImageQA_ATBatch(mel, leng, whisper_m, "cpu")
        ima = prep(Image.open(image_path)).unsqueeze(0)
        clip_feat = clipm.encode_image(ima).squeeze(0).float()
        np.save(out + "_clip_in.npy", ima.numpy()); np.save(out + "_clip_feat.npy", clip_feat.numpy())
        clip_b = torch.stack([clip_feat, clip_feat]); lens = [leng, leng]; task = ["ImageQA_A", "ImageQA_AT"]
    else:
        audio_feature, input_ids = get_input_ids_whisper_ATBatch(mel, leng, whisper_m, "cpu")
        clip_b = None; T0 = input_ids[0].size(1); lens = [T0 - 3, T0 - 3]; task = ["A1T2", "A1T2"]
    np.save(out + "_mel.npy", mel.numpy()); np.save(out + "_whisper_feat.npy", audio_feature[0].float().numpy())
    T = input_ids[0].size(1)
    json.dump({"leng": leng, "T": T, "image": bool(image_path), "ids": [x.tolist() for x in input_ids]}, open(out + "_prompt.json", "w"))
    model.set_kv_cache(batch_size=2, device="cpu")
    t = time.time()
    tA, tT = next_token_image_batch(model, audio_feature.float(), clip_b, input_ids, lens, task,
                                    input_pos=torch.arange(0, T), temperature=0.9, top_k=1, top_p=1.0)
    print("prefill", T, "positions", round(time.time() - t, 2), "s")
    outl = [[] for _ in range(8)]
    for i in range(7): outl[i].append(tA[i].tolist()[0])
    outl[7].append(tT.tolist()[0])
    pos = torch.tensor([T]); text_end = False
    t = time.time(); steps = 1
    for _ in range(max_steps):
        ids = []
        for i in range(7):
            a = tA[i].clone() + padded_text_vocabsize + i * 4160
            ids.append(torch.stack([a.to(torch.int32), torch.tensor([layershift(4097, i)])]))
        ids.append(torch.stack([tT.to(torch.int32), tT.to(torch.int32)]))
        tA, tT = next_token_image_batch(model, None, None, input_ids=ids, whisper_lens=None, task=None,
                                        input_pos=pos, temperature=0.9, top_k=1, top_p=1.0)
        steps += 1
        if text_end: tT = torch.tensor([inf._pad_t])
        if tA[-1] == inf._eoa: break
        if tT == inf._eot: text_end = True
        for i in range(7): outl[i].append(tA[i].tolist()[0])
        outl[7].append(tT.tolist()[0])
        pos = pos.add_(1)
    dt = time.time() - t
    print("decode", steps, "steps", round(dt, 2), "s =", round(steps / dt, 1), "steps/s")
    tt = outl[7][: outl[7].index(text_vocabsize)] if text_vocabsize in outl[7] else outl[7]
    text = tok.decode(torch.tensor(tt))
    print("TEXT:", text)
    audio = snac.decode(reconstruct_tensors(reconscruct_snac([list(x) for x in outl]), "cpu"))
    sf.write(out + "_out.wav", audio.squeeze().numpy(), 24000)
    json.dump({"tokens": outl, "text": text}, open(out + "_tokens.json", "w"))
    print("audio", round(audio.shape[-1] / 24000, 2), "s ->", out + "_out.wav")
