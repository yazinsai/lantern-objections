"""Transcribe + diarize audio from the lantern-audio volume on Modal.

Pipeline "qwen": Qwen3-ASR-1.7B (+ Qwen3-ForcedAligner-0.6B word times) and
NVIDIA Nemotron-3-Diarization, run in parallel on two GPUs, merged by word overlap.
Writes transcripts/qwen/<id>.json to the volume and samples/<id>.json locally.

modal run transcribe.py --ids ePlSGoCPYys,BOGaC6QHXDs
"""
import json, os, re, subprocess, time
import modal

app = modal.App("lantern-transcribe")
vol = modal.Volume.from_name("lantern-audio")
GPU = "L4"
hf = modal.Volume.from_name("lantern-hf-cache", create_if_missing=True)
mounts = {"/audio": vol, "/root/.cache/huggingface": hf}

asr_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "sox")
    .pip_install("qwen-asr==0.0.6", "torch")
)
diar_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "git", "build-essential")
    .pip_install("Cython", "packaging", "torch")
    # Nemotron-3-Diarization uses RoPE attention, which only NeMo main supports (3.0.0 fails).
    .pip_install("nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git")
)


def to_wav(video_id: str) -> str:
    src = next(f"/audio/{f}" for f in os.listdir("/audio") if f.startswith(video_id + "."))
    out = f"/tmp/{video_id}.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", out], check=True)
    return out


@app.function(image=asr_image, gpu=GPU, volumes=mounts, timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")])
def asr(video_id: str) -> dict:
    import torch
    from qwen_asr import Qwen3ASRModel
    wav = to_wav(video_id)
    t0 = time.time()
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=8, max_new_tokens=1024,
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map="cuda:0"))
    t1 = time.time()
    r = model.transcribe(audio=wav, language=None, return_time_stamps=True)[0]
    t2 = time.time()
    hf.commit()
    words = [(w.text, float(w.start_time), float(w.end_time)) for w in r.time_stamps]
    return {"language": r.language, "text": r.text, "words": words,
            "load_s": round(t1 - t0), "run_s": round(t2 - t1)}


@app.function(image=diar_image, gpu=GPU, volumes=mounts, timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface")])
def diarize(video_id: str) -> dict:
    from nemo.collections.asr.models import SortformerEncLabelModel
    wav = to_wav(video_id)
    t0 = time.time()
    m = SortformerEncLabelModel.from_pretrained("nvidia/Nemotron-3-Diarization")
    m.eval()
    # Model card's long-audio (30.4 s latency) streaming config, in 80 ms frames.
    sm = m.sortformer_modules
    sm.spkcache_len, sm.fifo_len, sm.chunk_len, sm.chunk_right_context, sm.spkcache_update_period = 264, 40, 340, 40, 300
    m._check_streaming_parameters()
    t1 = time.time()
    segs = m.diarize(audio=[wav], batch_size=1)[0]
    t2 = time.time()
    hf.commit()
    out = []
    for s in segs:  # "begin end speaker_N" strings
        b, e, spk = s.replace(",", " ").split() if isinstance(s, str) else s
        out.append((float(b), float(e), str(spk)))
    return {"segments": out, "load_s": round(t1 - t0), "run_s": round(t2 - t1)}


def punctuate(words, text):
    """Swap the aligner's bare words for the punctuated tokens of the ASR text (1:1 in order)."""
    key = lambda x: re.sub(r"[\W_]", "", x).lower()
    out, i = [], 0
    for tok in text.split():
        k = key(tok)
        if not k or i >= len(words):
            if out:
                out[-1][0] += " " + tok
            continue
        got, s, e = key(words[i][0]), words[i][1], words[i][2]
        i += 1
        while got != k and i < len(words) and k.startswith(got + key(words[i][0])[:1]):  # chunk seam fused words
            got += key(words[i][0]); e = words[i][2]; i += 1
        out.append([tok, s, e])
    return out + [list(w) for w in words[i:]]


def merge(words, text, turns, gap=1.5):
    """Speaker per sentence (duration-weighted vote over diarization turns), then group same-speaker runs.
    ponytail: one speaker per sentence; a mid-sentence interruption goes to whoever spoke longer."""
    text = re.sub(r"([.?!])(?=\S)", r"\1 ", text)  # chunks are joined with no space: "recently.The"
    toks = punctuate(words, text)
    sents, cur = [], []
    for t in toks:
        cur.append(t)
        if t[0][-1] in ".?!":
            sents.append(cur); cur = []
    if cur:
        sents.append(cur)
    segs = []
    for sent in sents:
        votes = {}
        for _, s, e in sent:
            for b, t, spk in turns:
                o = min(e, t) - max(s, b)
                if o > 0:
                    votes[spk] = votes.get(spk, 0) + o
        s, e = sent[0][1], sent[-1][2]
        spk = max(votes, key=votes.get) if votes else (segs[-1]["speaker"] if segs else "?")
        txt = " ".join(t[0] for t in sent)
        if segs and segs[-1]["speaker"] == spk and s - segs[-1]["end"] < gap:
            segs[-1]["text"] += " " + txt
            segs[-1]["end"] = round(e, 2)
        else:
            segs.append({"start": round(s, 2), "end": round(e, 2), "speaker": spk, "text": txt})
    return segs


@app.function(image=modal.Image.debian_slim(), secrets=[modal.Secret.from_name("huggingface")])
def env_keys() -> list:
    return sorted(k for k in os.environ if "HF" in k or "HUGGING" in k)


@app.local_entrypoint()
def main(ids: str = "ePlSGoCPYys", keys: bool = False):
    if keys:
        print(env_keys.remote())
        return
    os.makedirs("samples", exist_ok=True)
    for vid in ids.split(","):
        a, d = asr.spawn(vid), diarize.spawn(vid)
        a, d = a.get(), d.get()
        segs = merge(a["words"], a["text"], d["segments"])
        dur = max((w[2] for w in a["words"]), default=0)
        doc = {"id": vid, "pipeline": "qwen3-asr-1.7b+nemotron-3-diarization", "gpu": GPU,
               "language": a["language"], "audio_s": round(dur),
               "asr": {k: a[k] for k in ("load_s", "run_s")}, "diar": {k: d[k] for k in ("load_s", "run_s")},
               "segments": segs, "text": a["text"], "words": a["words"], "turns": d["segments"]}
        local = f"samples/{vid}.json"
        with open(local, "w") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        with vol.batch_upload(force=True) as b:
            b.put_file(local, f"/transcripts/qwen/{vid}.json")
        print(vid, json.dumps({k: doc[k] for k in ("language", "audio_s", "asr", "diar")}), len(segs), "segments")
