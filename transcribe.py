"""Transcribe + diarize audio from the lantern-audio volume on Modal.

Pipeline "qwen": Qwen3-ASR-1.7B (+ Qwen3-ForcedAligner-0.6B word times) and
NVIDIA Nemotron-3-Diarization, run in parallel on two GPUs, merged by word overlap.
Writes transcripts/qwen/<id>.json to the volume.

modal run transcribe.py::asr      # these two run as separate processes, side by side
modal run transcribe.py::diar
modal run transcribe.py::combine_all   # once both are done; --ids a,b limits any stage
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
    vol.reload()  # files may have landed after this container started
    src = next(f"/audio/{f}" for f in os.listdir("/audio") if f.startswith(video_id + "."))
    out = f"/tmp/{video_id}.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", out], check=True)
    return out


def saved(stage, vid):
    return os.path.exists(f"/audio/{stage}/{vid}.json")


def save(stage, vid, doc):
    os.makedirs(f"/audio/{stage}", exist_ok=True)
    with open(f"/audio/{stage}/{vid}.json", "w") as f:
        json.dump(doc, f, ensure_ascii=False)
    vol.commit()


@app.cls(image=asr_image, gpu="H100", volumes=mounts, timeout=60 * 60, max_containers=10,
         secrets=[modal.Secret.from_name("huggingface")])
class ASR:
    @modal.enter()
    def load(self):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0",
            max_inference_batch_size=32, max_new_tokens=1024,
            forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
            forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map="cuda:0"))
        hf.commit()

    @modal.method()
    def run(self, ids: list[str]) -> str:
        """Several videos per call: one video alone leaves most of an H100 idle."""
        ids = [v for v in ids if not saved("asr", v)]
        if ids:
            wavs = [to_wav(v) for v in ids]
            t = time.time()
            rs = self.model.transcribe(audio=wavs, language="English", return_time_stamps=True)
            for v, r in zip(ids, rs):
                words = [(w.text, float(w.start_time), float(w.end_time)) for w in r.time_stamps]
                save("asr", v, {"language": r.language, "text": r.text, "words": words,
                                "run_s": round(time.time() - t), "batch": len(ids)})
        return ",".join(ids)


@app.cls(image=diar_image, gpu=GPU, volumes=mounts, timeout=60 * 60, max_containers=4,
         secrets=[modal.Secret.from_name("huggingface")])
class Diar:
    @modal.enter()
    def load(self):
        from nemo.collections.asr.models import SortformerEncLabelModel
        m = SortformerEncLabelModel.from_pretrained("nvidia/Nemotron-3-Diarization")
        m.eval()
        # Model card's long-audio (30.4 s latency) streaming config, in 80 ms frames.
        sm = m.sortformer_modules
        sm.spkcache_len, sm.fifo_len, sm.chunk_len, sm.chunk_right_context, sm.spkcache_update_period = 264, 40, 340, 40, 300
        m._check_streaming_parameters()
        self.m = m
        hf.commit()

    @modal.method()
    def run(self, video_id: str) -> str:
        if saved("diar", video_id):
            return video_id
        wav = to_wav(video_id)
        t = time.time()
        segs = self.m.diarize(audio=[wav], batch_size=1)[0]
        out = []
        for s in segs:  # "begin end speaker_N" strings
            b, e, spk = s.replace(",", " ").split() if isinstance(s, str) else s
            out.append((float(b), float(e), str(spk)))
        save("diar", video_id, {"segments": out, "run_s": round(time.time() - t)})
        return video_id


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


@app.function(image=modal.Image.debian_slim(python_version="3.12"), volumes=mounts, timeout=600)
def combine(vid: str) -> dict:
    """Merge saved ASR + diarization outputs into transcripts/qwen/<id>.json."""
    vol.reload()
    out = f"/audio/transcripts/qwen/{vid}.json"
    if os.path.exists(out):
        return {"id": vid, "skipped": True}
    a, d = (json.load(open(f"/audio/{st}/{vid}.json")) for st in ("asr", "diar"))
    segs = merge(a["words"], a["text"], d["segments"])
    dur = max((w[2] for w in a["words"]), default=0)
    doc = {"id": vid, "pipeline": "qwen3-asr-1.7b+nemotron-3-diarization", "gpu": GPU,
           "language": a["language"], "audio_s": round(dur),
           "asr": {"run_s": a["run_s"]}, "diar": {"run_s": d["run_s"]},
           "segments": segs, "text": a["text"], "words": a["words"], "turns": d["segments"]}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f, ensure_ascii=False)
    vol.commit()
    return {"id": vid, "audio_s": doc["audio_s"], "segments": len(segs)}


def pending(ids):
    names = {e.path.split("/")[-1] for e in vol.listdir("/")}
    try:
        done = {e.path.split("/")[-1].split(".")[0] for e in vol.listdir("/transcripts/qwen")}
    except modal.exception.NotFoundError:
        done = set()
    audio = sorted({n.split(".")[0] for n in names if n.endswith((".webm", ".m4a", ".opus", ".mp4"))})
    return ids.split(",") if ids else [v for v in audio if v not in done]


def run_stage(name, fn, todo):
    ok = 0
    for r in fn.map(todo, return_exceptions=True, wrap_returned_exceptions=False, order_outputs=False):
        if isinstance(r, str):
            ok += 1
            if ok % 10 == 0:
                print(f"{name} {ok}/{len(todo)}", flush=True)
        else:
            print(name, "ERROR", repr(r)[:300], flush=True)
    print(f"{name} done {ok}/{len(todo)}", flush=True)


@app.local_entrypoint()
def asr(ids: str = "", batch: int = 6):
    todo = pending(ids)
    run_stage("asr", ASR().run, [todo[i:i + batch] for i in range(0, len(todo), batch)])


@app.local_entrypoint()
def diar(ids: str = ""):
    run_stage("diar", Diar().run, pending(ids))


@app.function(image=modal.Image.debian_slim(python_version="3.12"), volumes=mounts, timeout=900)
def not_english() -> list:
    """Videos whose transcript isn't English: YouTube served an auto-dubbed track."""
    vol.reload()
    common = {"the", "and", "you", "is", "to", "a", "of", "that", "it", "i", "in", "what", "this", "not"}
    bad = []
    for f in os.listdir("/audio/asr"):
        words = json.load(open(f"/audio/asr/{f}"))["text"].split()
        hits = sum(re.sub(r"[^a-z]", "", w.lower()) in common for w in words)
        if hits < 0.2 * max(1, len(words)):
            bad.append(f[:-5])
    return sorted(bad)


@app.local_entrypoint()
def check_lang():
    print(",".join(not_english.remote()))


@app.local_entrypoint()
def combine_all(ids: str = ""):
    todo = pending(ids)
    ok = sum(1 for r in combine.map(todo, return_exceptions=True, wrap_returned_exceptions=False) if isinstance(r, dict))
    print(f"{ok}/{len(todo)} transcripts")
