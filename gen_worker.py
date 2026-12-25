# Hugging Face transformers ile toplu üretim. Ayrı bir süreçte çalışır; bitince GPU belleği tamamen boşalır.
# Yarıda kalırsa (kapanma, hata) aynı komutu tekrar çalıştır: kaldığı yerden devam eder.
import argparse, json, os, time
import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig,
                          StoppingCriteria, StoppingCriteriaList)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--quantization", default=None)          # "bitsandbytes" -> 4-bit
ap.add_argument("--mode", choices=["chat", "completion"], required=True)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--loras", default=None)                 # "s1=yol,s2=yol"
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--top_p", type=float, default=1.0)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--batch_size", type=int, default=32)     # aynı anda üretilen çözüm (dizi) sayısı
ap.add_argument("--quorum", type=float, default=1.0)     # 0.95: grubun %95'i bitince kalanlar kesilir
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
torch.manual_seed(a.seed)
# Worker VRAM'in en fazla %85'ini kullanır. Windows, VRAM dolunca hata vermek yerine sistem RAM'ine taşıyor ve
# üretim kat kat yavaşlıyor; bu sınır taşma yerine bellek hatası verdirir ve batch kendiliğinden küçülür.
torch.cuda.set_per_process_memory_fraction(0.85)
STOP = "\nProblem:"

rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Bütün modeller (Qwen3, Phi-4-mini, SmolLM3, OLMo-3) transformers'ın içinde var; depodaki özel koda gerek yok.
kw = dict(dtype=torch.bfloat16, device_map="cuda")
if a.quantization == "bitsandbytes":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()

# Üretim ayarlarını her modelde aynı tutmak için modelin kendi varsayılanları yerine açıkça veriyorum.
eos = model.generation_config.eos_token_id or tok.eos_token_id
EOS_IDS = torch.tensor(eos if isinstance(eos, list) else [eos], device="cuda")

class StopWhenMostDone(StoppingCriteria):
    # Gruptaki bütün diziler en uzun dizi bitene kadar bekler. Dizilerin %95'i bitince kalan uzun
    # çözümleri worker keser: bunlar neredeyse hep yanlış, "length" etiketi aldıkları için de eğitime girmez.
    def __init__(self, n_seq):
        self.done = torch.zeros(n_seq, dtype=torch.bool, device="cuda")
    def __call__(self, input_ids, scores, **kw):
        self.done |= torch.isin(input_ids[:, -1], EOS_IDS)
        return self.done | (self.done.float().mean() >= a.quorum)
GEN_CFG = GenerationConfig(max_new_tokens=a.max_tokens, num_return_sequences=a.n,
                           pad_token_id=tok.pad_token_id, eos_token_id=eos,
                           do_sample=a.temperature > 0,
                           temperature=a.temperature if a.temperature > 0 else 1.0,
                           top_p=a.top_p if a.temperature > 0 else 1.0, top_k=50 if a.temperature > 0 else None,
                           stop_strings=[STOP] if a.mode == "completion" else None)

def prompt_of(r):
    if a.mode == "chat":
        return tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    return r["prompt"]

prompts = {r["qid"]: prompt_of(r) for r in rows}
lengths = {q: len(tok(p, add_special_tokens=False)["input_ids"]) for q, p in prompts.items()}

def generate(qids):
    enc = tok([prompts[q] for q in qids], return_tensors="pt", padding=True,
              add_special_tokens=(a.mode == "completion")).to("cuda")
    extra = {}
    if a.mode == "chat" and a.quorum < 1.0:
        extra["stopping_criteria"] = StoppingCriteriaList([StopWhenMostDone(len(qids) * a.n)])
    with torch.no_grad():
        out = model.generate(**enc, generation_config=GEN_CFG, tokenizer=tok, **extra)
    new = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(new, skip_special_tokens=True)
    n_tok = (new != tok.pad_token_id).sum(dim=1).tolist()
    ended = torch.isin(new, EOS_IDS).any(dim=1).tolist()     # dizi kendi bitirdi mi (EOS üretti mi)?
    return texts, n_tok, ended

def run(out_path):
    part = out_path + ".part"
    if os.path.exists(out_path):
        have = {json.loads(l)["qid"] for l in open(out_path, encoding="utf-8") if l.strip()}
        if set(prompts) <= have:
            print("zaten var, atlanıyor:", out_path, flush=True)
            return
        os.replace(out_path, part)          # listeye yeni sorular eklenmiş: eksikleri üret
    done = set()
    if os.path.exists(part):
        done = {json.loads(l)["qid"] for l in open(part, encoding="utf-8") if l.strip()}
    todo = sorted([q for q in prompts if q not in done], key=lambda q: -lengths[q])   # uzunlar önce: bellek sorunu erken çıksın
    print(f"{len(done)} soru daha önce bitmiş, {len(todo)} soru kaldı.", flush=True)
    bs, i, t0, made = a.batch_size, 0, time.time(), 0        # bs: aynı anda üretilen dizi sayısı
    with open(part, "a", encoding="utf-8") as f:
        while i < len(todo):
            batch = todo[i:i + max(1, bs // a.n)]                # soru sayısı = dizi sayısı / soru başına çözüm
            try:
                texts, n_tok, ended = generate(batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= a.n and len(batch) == 1:
                    raise
                bs = max(1, bs // 2)
                print("Bellek yetmedi, aynı anda üretilen çözüm sayısı", bs, "yapıldı.", flush=True)
                continue
            for k, q in enumerate(batch):
                for j in range(a.n):
                    text, m = texts[k * a.n + j], n_tok[k * a.n + j]
                    if a.mode == "chat":
                        finish = "stop" if ended[k * a.n + j] else "length"
                    else:
                        finish = "length" if m >= a.max_tokens else "stop"
                    if a.mode == "completion" and STOP in text:
                        text = text.split(STOP)[0]
                    f.write(json.dumps({"qid": q, "sample": j, "text": text, "finish": finish},
                                       ensure_ascii=False) + "\n")
                    made += m
            f.flush()
            i += len(batch)
            el = time.time() - t0
            # Worker uzun soruları önce işlediği için kalan süre tahmini başta karamsardır, zamanla düşer.
            print(f"{i}/{len(todo)} soru | {made / el:.0f} token/sn | kalan ~{el / i * (len(todo) - i) / 60:.0f} dk", flush=True)
    os.replace(part, out_path)
    print("yazıldı:", out_path, flush=True)

if a.loras:
    from peft import PeftModel
    loras = [x.split("=", 1) for x in a.loras.split(",")]
    model = PeftModel.from_pretrained(model, loras[0][1], adapter_name=loras[0][0])
    for name, path in loras[1:]:
        model.load_adapter(path, adapter_name=name)
    model.eval()
    for name, _ in loras:
        model.set_adapter(name)
        run(a.output.replace(".jsonl", f"_{name}.jsonl"))
else:
    run(a.output)
