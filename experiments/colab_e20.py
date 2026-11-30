# NeuroSync FYP - E20: richer spatial patch-token targets on top of E19 (plain 94.4/99.9, CSLS 99.1/100.0). PRE-REGISTERED PLAN (committed before running).
# AI-ASSISTED: written by Claude (Anthropic) for Saad Arif; declare in the AI Use Statements.
# Change vs E19 (nothing else changes: same brain encoder, recipe, adapter, 25 epochs, rep-aug, 3 seeds in phase B):
#  (a) two more DINOv2-large patch layers: P_L10 and P_L16 (8x8 grid, 1024-d), added to P_L8, P_L12, P_d6 and CLIP;
#  (b) a small set of fixed fusion sets I-N (below) incl. N = weights proportional to single-teacher validation top-1 (one principled rule, no weight search).
# PHASE A (validation only, NO test data): subjects 1-3, seeds 0-1, 200 held-out images, selection on PLAIN score. Baseline = E19 fusion H (clip .1, P_L8 .3, P_L12 .3, P_d6 .3)
# recomputed on the same runs. Decision rule fixed in advance: run phase B only if the best set beats H by >= 2.0 val top-1 points; otherwise E19 stays the final result.
# PHASE B (test): subjects 1-10, 3 seeds per teacher, plain and CSLS(k=1) separately, S01 shuffled-label control, paired vs E19 per-subject values.
# Not tried (out of scope): full 16x16 grids (GPU memory), test-time augmentation (test EEG is already the mean of 80 repetitions), more seeds.
import os, glob, json, time, subprocess, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sh = lambda c: subprocess.run(c, shell=True, check=True)
URL = {1:"nb8wr",2:"u43p5",3:"fy4n6",4:"py8jz",5:"2cn7v",6:"bd83f",7:"mw8hr",8:"n9bzm",9:"fv6jz",10:"8fyu9"}
SIZE = {1:1071722467,2:1071516660,3:1071567672,4:1071421033,5:1072655693,6:1072667739,7:1071671310,8:1071848309,9:1071469818,10:1071595380}
E19P = [96.5, 94.0, 97.0, 90.5, 90.5, 97.0, 93.0, 95.5, 92.5, 97.5]   # E19 plain per-subject test top-1
E19C = [99.5, 99.5, 99.5, 97.0, 98.0, 99.5, 99.5, 99.5, 98.5, 100.0]   # E19 CSLS(k=1) per-subject test top-1
THRESH = 2.0; dev = "cuda"; os.makedirs("data", exist_ok=True)
print("start", time.strftime("%Y-%m-%d %H:%M:%S"), torch.cuda.get_device_name(0), flush=True)
if not os.path.exists("data/image_metadata.npy"): sh("wget -q -O data/image_metadata.npy https://osf.io/download/qkgtf/")
meta = np.load("data/image_metadata.npy", allow_pickle=True).item()
tf, ef = list(meta["train_img_files"]), list(meta["test_img_files"])
need_img = not os.path.isdir("data/img")
if need_img:
    sh("wget -q -O data/test_images.zip https://osf.io/download/znu7b/"); sh("wget -q -O data/training_images.zip https://osf.io/download/3v527/")
    sh("unzip -q -o data/test_images.zip -d data/img; unzip -q -o data/training_images.zip -d data/img")
paths = {f: os.path.join(r, f) for r, _, fs in os.walk("data/img") for f in fs if f.endswith(".jpg")}
print("images matched:", sum(f in paths for f in tf + ef), "of", len(tf) + len(ef), flush=True)
from PIL import Image
from torchvision import transforms
class DS(torch.utils.data.Dataset):
    def __init__(s, files, pre): s.f, s.p = files, pre
    def __len__(s): return len(s.f)
    def __getitem__(s, i): return s.p(Image.open(paths[s.f[i]]).convert("RGB"))
def loader(files, pre): return torch.utils.data.DataLoader(DS(files, pre), batch_size=128, num_workers=2)
tfm = transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
# ---- patch-token features (cached; E19 files for P_L8, P_L12, P_d6 are reused if present) ----
for name, tag, ls in (("facebook/dinov2-large", "PL", [8, 12, 10, 16]), ("facebook/dinov2-base", "Pb", [6])):
    ls = [l for l in ls if not os.path.exists("data/p_%s_l%d_test.npy" % (tag, l))]
    if not ls: continue
    from transformers import AutoModel
    dm = AutoModel.from_pretrained(name).cuda().eval().half()
    for split, files in (("test", ef), ("train", tf)):
        outs = {l: [] for l in ls}
        with torch.no_grad():
            for x in loader(files, tfm):
                hs = dm(pixel_values=x.cuda().half(), output_hidden_states=True).hidden_states
                for l in ls:
                    p = hs[l][:, 1:, :]; B, N, D = p.shape; g = int(N ** 0.5)
                    p = p.reshape(B, g, g, D).permute(0, 3, 1, 2); p = F.avg_pool2d(p.float(), 2).permute(0, 2, 3, 1)
                    outs[l].append(p.half().cpu())
        for l in ls: np.save("data/p_%s_l%d_%s.npy" % (tag, l, split), torch.cat(outs[l]).numpy())
        del outs
    del dm; torch.cuda.empty_cache(); print(name, "patch features done", ls, flush=True)
# ---- rebuild CLS feature caches if the runtime was recycled (same extraction as E16 colab_multiteacher.py: CLIP ViT-B/32 laion2b, DINOv2-base layers 4/6/8, DINOv2-large layers 8/12) ----
if not os.path.exists("data/f_ViT-B-32_train.npy"):
    sh("pip -q install open_clip_torch"); import open_clip
    cm, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); cm = cm.cuda().eval().half()
    for tag, files in (("test", ef), ("train", tf)):
        out = []
        with torch.no_grad():
            for x in loader(files, pre): out.append(F.normalize(cm.encode_image(x.cuda().half()).float(), dim=-1).cpu())
        np.save("data/f_ViT-B-32_%s.npy" % tag, torch.cat(out).numpy())
    del cm; torch.cuda.empty_cache(); print("clip features done", flush=True)

def prep(tr, te):   # centre by the TRAIN mean, then L2-normalise
    mu = tr.mean(0, keepdims=True); return F.normalize(torch.tensor(tr - mu), dim=-1), F.normalize(torch.tensor(te - mu), dim=-1)
def prep_patch(tag, l):   # standardise per channel with TRAIN statistics; stays on CPU in fp16 (moved to GPU per teacher when training)
    tr = np.load("data/p_%s_l%d_train.npy" % (tag, l), mmap_mode="r"); te = np.load("data/p_%s_l%d_test.npy" % (tag, l), mmap_mode="r")
    sub = np.asarray(tr[::8]).astype(np.float32).reshape(-1, tr.shape[-1]); mu = torch.tensor(sub.mean(0)); sd = torch.tensor(sub.std(0) + 1e-6); del sub
    def f(a):
        out = torch.empty(a.shape, dtype=torch.float16)
        for i in range(0, len(a), 1000): out[i:i+1000] = ((torch.tensor(np.asarray(a[i:i+1000])).float() - mu) / sd).half()
        return out
    return f(tr), f(te)
TG = {"clip": prep(np.load("data/f_ViT-B-32_train.npy"), np.load("data/f_ViT-B-32_test.npy"))}
for k, (tag, l) in {"P_L8": ("PL", 8), "P_L10": ("PL", 10), "P_L12": ("PL", 12), "P_L16": ("PL", 16), "P_d6": ("Pb", 6)}.items(): TG[k] = prep_patch(tag, l)
KIND = {"clip": "vec", "P_L8": "patch", "P_L10": "patch", "P_L12": "patch", "P_L16": "patch", "P_d6": "patch"}
print("teachers:", {k: tuple(TG[k][0].shape) for k in TG}, flush=True)
concepts = np.array(meta["train_img_concepts"]); vcon = np.random.RandomState(123).choice(np.unique(concepts), 20, replace=False)
isval = np.isin(concepts, vcon); print("val images:", int(isval.sum()), "train images:", int((~isval).sum()), flush=True)
class Net(nn.Module):   # E19/E18 mlp0 brain encoder + a target head (linear for vectors, RPA-style adapter for patch grids, mean+linear for the control)
    def __init__(s, shape, kind, ch=17, T=100, h=1024):
        super().__init__(); s.kind = kind
        s.inp = nn.Linear(ch * T, h); s.mlp = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h)); s.ln = nn.LayerNorm(h)
        s.logit_scale = nn.Parameter(torch.tensor(2.659))
        if kind == "vec": s.tproj = nn.Linear(shape[-1], h)
        else:
            D = shape[-1]; s.tproj = nn.Linear(D, h)
            if kind == "patch":
                s.c1 = nn.Conv2d(D, 256, 1); s.g1 = nn.GroupNorm(32, 256); s.c2 = nn.Conv2d(256, 256, 3, padding=1); s.g2 = nn.GroupNorm(32, 256)
                s.c3 = nn.Conv2d(256, D, 1); s.g3 = nn.GroupNorm(32, D); s.act = nn.GELU()
    def brain(s, x): h = s.inp(x.flatten(1)); return F.normalize(s.ln(h + s.mlp(h)), dim=-1)
    def target(s, y):
        if s.kind == "vec": return F.normalize(s.tproj(y), dim=-1)
        x = y.float().permute(0, 3, 1, 2)
        if s.kind == "patch":
            u = s.act(s.g1(s.c1(x))); u = s.act(s.g2(s.c2(u))); u = s.act(s.g3(s.c3(u))); x = x + u
        return F.normalize(s.tproj(x.mean((2, 3))), dim=-1)

def batch(X4, idx):
    x = X4[idx]; k = torch.randint(1, 5, (len(idx),), device=dev)
    mask = (torch.rand(len(idx), 4, device=dev).argsort(1).argsort(1) < k[:, None]).float()
    return (x * mask[:, :, None, None]).sum(1) / k[:, None, None].float()

def train(X4, Y, kind, seed, shuffle=False, epochs=25, bs=1024):
    torch.manual_seed(seed); np.random.seed(seed); Y = Y.to(dev)
    if shuffle: Y = Y[torch.randperm(len(Y), device=dev)]
    m = Net(tuple(Y.shape[1:]), kind).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4); steps = epochs * ((len(X4) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / 10 if t < 10 else 0.5 * (1 + np.cos(np.pi * (t - 10) / max(1, steps - 10))))
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X4), device=dev)
        for i in range(0, len(X4), bs):
            idx = perm[i:i+bs]; z = m.brain(batch(X4, idx)); y = m.target(Y[idx])
            lg = m.logit_scale.exp().clamp(max=100) * z @ y.T; lab = torch.arange(len(idx), device=dev)
            loss = (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m

@torch.no_grad()
def sim(m, X, Ygal): m.eval(); return (m.brain(X.to(dev)) @ m.target(Ygal.to(dev)).T).cpu()
def accS(S):
    rank = S.argsort(1, descending=True); gt = torch.arange(S.shape[0]).unsqueeze(1)
    return (rank[:, :1] == gt).any(1).float().mean().item() * 100, (rank[:, :5] == gt).any(1).float().mean().item() * 100
def zrow(S): return (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True)
def fusew(Ss, W): return sum(w * zrow(Ss[k]) for k, w in W.items())
def csls(S, k): return 2 * S - S.topk(k, 1).values.mean(1, keepdim=True) - S.topk(k, 0).values.mean(0, keepdim=True)
FUS = {"H": {"clip": .1, "P_L8": .3, "P_L12": .3, "P_d6": .3},
       "I": {"clip": .1, "P_L8": .2, "P_L10": .2, "P_L12": .2, "P_L16": .15, "P_d6": .15},
       "J": {"P_L8": .25, "P_L10": .25, "P_L12": .25, "P_L16": .25},
       "K": {"clip": .1, "P_L10": .3, "P_L12": .3, "P_L16": .3},
       "L": {"clip": .1, "P_L8": .25, "P_L12": .25, "P_d6": .2, "P_L16": .2},
       "M": {"clip": .1, "P_L8": .2, "P_L10": .2, "P_L12": .2, "P_L16": .2, "P_d6": .1}}
TEACH = ["clip", "P_L8", "P_L10", "P_L12", "P_L16", "P_d6"]

def load(s):
    z = "data/sub-%02d.zip" % s; d = "data/sub-%02d" % s
    if not os.path.isdir(d):
        sh("wget -q -O %s https://osf.io/download/%s/" % (z, URL[s])); assert os.path.getsize(z) == SIZE[s]
        sh("unzip -q -o %s -d %s; rm -f %s" % (z, d, z))
    tr = np.load(glob.glob(d + "/**/preprocessed_eeg_training.npy", recursive=True)[0], allow_pickle=True).item()
    te = np.load(glob.glob(d + "/**/preprocessed_eeg_test.npy", recursive=True)[0], allow_pickle=True).item()
    return torch.tensor(tr["preprocessed_eeg_data"], dtype=torch.float32).to(dev), torch.tensor(te["preprocessed_eeg_data"].mean(1), dtype=torch.float32)

# ---------------- Phase A: validation only ----------------
vt = torch.tensor(isval); SV = {}
for s in (1, 2, 3):
    X4, _ = load(s); Xv = X4[vt.to(dev)].mean(1); Xt = X4[~vt.to(dev)]
    for seed in (0, 1):
        for k in TEACH:
            Ytr = TG[k][0]; m = train(Xt, Ytr[~vt], KIND[k], seed); SV[(s, seed, k)] = sim(m, Xv, Ytr[vt])
            a_, b_ = accS(SV[(s, seed, k)]); print("VAL S%02d seed%d %-6s %.1f/%.1f" % (s, seed, k, a_, b_), flush=True); del m; torch.cuda.empty_cache()
    del X4, Xv, Xt; torch.cuda.empty_cache()
runs = [(s, sd) for s in (1, 2, 3) for sd in (0, 1)]
single = {k: np.mean([accS(SV[(s, sd, k)])[0] for s, sd in runs]) for k in TEACH}
print("PHASE A single-teacher mean val top-1:"); [print("  %-6s %.1f" % (k, single[k])) for k in TEACH]
tot = sum(single.values()); FUS["N"] = {k: single[k] / tot for k in TEACH}
fz = {}; fc = {}
for fn, W in FUS.items():
    Fr = {r: fusew({k: SV[(r[0], r[1], k)] for k in W}, W) for r in runs}
    fz[fn] = np.mean([accS(Fr[r])[0] for r in runs]); fc[fn] = np.mean([accS(csls(Fr[r], 1))[0] for r in runs])
print("PHASE A fusion sets (mean val top-1): plain | CSLS k=1 (info only)")
for fn in FUS: print("  %-3s %.1f | %.1f   %s" % (fn, fz[fn], fc[fn], {k: round(v, 2) for k, v in FUS[fn].items()}))
base = fz["H"]; bf = max(fz, key=fz.get); gain = fz[bf] - base
print("PHASE A: best (plain) = %s, val %.1f vs E19 fusion H %.1f, gain %+.1f (threshold +%.1f) -> %s" % (bf, fz[bf], base, gain, THRESH, "RUN phase B" if gain >= THRESH else "STOP (E19 stays the final result)"), flush=True)

# ---------------- Phase B: test, only if phase A passes the pre-set threshold ----------------
if gain >= THRESH:
    W = FUS[bf]; res = []
    for s in range(1, 11):
        X4, Xte = load(s); E = {}
        for k in W: E[k] = sum(zrow(sim(train(X4, TG[k][0], KIND[k], seed), Xte, TG[k][1])) for seed in (0, 1, 2)) / 3
        Fz = fusew(E, W); pa, pb = accS(Fz); ca, cb = accS(csls(Fz, 1))
        res.append((s, pa, pb, ca, cb)); print("S%02d plain %.1f/%.1f | CSLS(k=1) %.1f/%.1f | E19 plain %.1f CSLS %.1f [%s]" % (s, pa, pb, ca, cb, E19P[s - 1], E19C[s - 1], time.strftime("%H:%M:%S")), flush=True)
        if s == 1:
            C = {k: sim(train(X4, TG[k][0], KIND[k], 0, shuffle=True), Xte, TG[k][1]) for k in W}
            xa, xb = accS(fusew(C, W)); print("S01 shuffled-label control (plain): %.1f/%.1f" % (xa, xb), flush=True)
        json.dump(res, open("data/results_e20.json", "w")); del X4; torch.cuda.empty_cache()
    R = np.array(res); d = R[:, 1] - np.array(E19P); d2 = R[:, 3] - np.array(E19C)
    print("ACROSS fusion %s: plain %.1f+/-%.1f / %.1f+/-%.1f | CSLS(k=1) %.1f+/-%.1f / %.1f+/-%.1f" % (bf, R[:,1].mean(), R[:,1].std(ddof=1), R[:,2].mean(), R[:,2].std(ddof=1), R[:,3].mean(), R[:,3].std(ddof=1), R[:,4].mean(), R[:,4].std(ddof=1)))
    print("PAIRED plain vs E19 plain: %+.1f+/-%.1f (better in %d/10) | CSLS vs E19 CSLS: %+.1f+/-%.1f (better in %d/10)" % (d.mean(), d.std(ddof=1), (d > 0).sum(), d2.mean(), d2.std(ddof=1), (d2 > 0).sum()))
