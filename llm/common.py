"""成员 B 的公共工具：路径、种子、数据读取、jsonl 缓存、成本记录、三种推理后端。

后端：
  vllm  —— 正式运行（CUDA 服务器），生成用
  hf    —— transformers，生成的后备方案；取隐藏状态固定用它（见 forward_hidden.py）
  dummy —— 不加载任何模型，输出随机但格式正确的结果，只用来在没有显卡的机器上跑通流程
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get("CAF_LLM", "Qwen/Qwen3-4B")
SEED = 2026

# 7.1 节采样参数（Qwen 官方推荐值）
NOTHINK = dict(temperature=0.7, top_p=0.8, max_tokens=64)
THINK = dict(temperature=0.6, top_p=0.95, max_tokens=768)


# ---------------------------------------------------------------- 路径
def lang_of(market: str) -> str:
    return "zh" if "CN" in market.upper() else "en"


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def art_dir(market: str) -> Path:
    return _mk(ROOT / "artifacts" / market)


def llm_dir(market: str, tag: str = "main") -> Path:
    """大模型原始输出与中间结果：artifacts/{M}/llm/{tag}/"""
    return _mk(art_dir(market) / "llm" / tag)


def logs_dir(*sub) -> Path:
    return _mk(ROOT.joinpath("logs", *sub))


def results_dir() -> Path:
    return _mk(ROOT / "results")


def set_seed(s: int = SEED) -> None:
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
    except ImportError:
        pass


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


# ---------------------------------------------------------------- 数据
def load_headlines(market: str) -> pd.DataFrame:
    """读 A 交付的 headlines.parquet（接口 v1.1：hid, ticker, date, text, split, company）。

    提示词里的公司名用 company（美股 = raw csv 的 name，A 股 = 股票简称）；旧版 v1 没有这一列时退回 ticker。
    """
    df = pd.read_parquet(art_dir(market) / "headlines.parquet")
    miss = {"hid", "ticker", "date", "text", "split"} - set(df.columns)
    if miss:
        raise ValueError(f"headlines.parquet 缺少字段 {miss}")
    if "company" not in df.columns:
        df["company"] = df["name"] if "name" in df.columns else df["ticker"]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)


def dtype_kw(dtype) -> dict:
    """transformers 4.56 起 from_pretrained 的 torch_dtype 改名为 dtype（5.x 对旧名报弃用警告）。"""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def handoff(df: pd.DataFrame, market: str, name: str, tag: str, limit) -> None:
    """早期交接给 A 的副本：complexity/{M}_{name}.parquet（docs/interfaces.md「B 的两份早期交接」）。
    只在正式全量运行（tag=main、不限条数）时写，测速和调试不会覆盖。"""
    if tag != "main" or limit:
        return
    path = ROOT / "complexity" / f"{market}_{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"→ 交给 A：{path}（{len(df)} 行）")


def maybe_limit(df: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """测速用：随机取 limit 条（固定种子）。"""
    if limit and limit < len(df):
        return df.sample(limit, random_state=SEED).reset_index(drop=True)
    return df


# ---------------------------------------------------------------- jsonl 缓存（断点续跑）
def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:  # 上次被中断时写了半行
                    pass
    return out


def append_jsonl(path: Path, recs: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_keys(path: Path, key: str = "hid") -> set:
    return {r[key] for r in read_jsonl(path)}


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def stable_hash(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


# ---------------------------------------------------------------- 成本记录（10.6 节）
class CostLog:
    """with CostLog(market, step, tag) as cl: ...; cl.add(n_items, in_tok, out_tok)
    每次运行写一个 json 到 logs/cost/{tag}/，eval/llm_cost.py 汇总。"""

    def __init__(self, market: str, step: str, tag: str = "main", **meta):
        self.market, self.step, self.tag, self.meta = market, step, tag, meta
        self.n_items = self.in_tok = self.out_tok = self.n_calls = 0
        self.extra: dict = {}

    def add(self, n_items=0, in_tok=0, out_tok=0, n_calls=0):
        self.n_items += int(n_items)
        self.in_tok += int(in_tok)
        self.out_tok += int(out_tok)
        self.n_calls += int(n_calls)

    def __enter__(self):
        self.t0 = time.time()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        sec = time.time() - self.t0
        peak, gpu = None, None
        try:
            import torch
            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_allocated() / 2**30
                gpu = torch.cuda.get_device_name(0)
        except ImportError:
            pass
        rec = dict(market=self.market, step=self.step, tag=self.tag, n_items=self.n_items,
                   n_calls=self.n_calls, in_tokens=self.in_tok, out_tokens=self.out_tok,
                   seconds=round(sec, 2), peak_mem_gb=peak, gpu=gpu, commit=git_commit(),
                   finished=exc[0] is None, time=datetime.now().isoformat(timespec="seconds"),
                   **self.meta, **self.extra)
        p = logs_dir("cost", self.tag) / f"{self.market}_{self.step}_{datetime.now():%Y%m%d_%H%M%S}.json"
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        print(f"[cost] {self.step}: {self.n_items} 条, in {self.in_tok} / out {self.out_tok} tok, {sec/60:.1f} 分钟 → {p.name}")
        return False


# ---------------------------------------------------------------- 推理后端
class Backend:
    """统一接口：
        chat(user, system=None, thinking=False, prefix="") -> 提示词字符串
        generate(prompts, n, temperature, top_p, max_tokens) -> [{"n_in": int, "outs": [{"text","n_tok","finish"}]}]
    """

    def __init__(self, kind: str = "vllm", model: str = DEFAULT_MODEL, seed: int = SEED,
                 max_model_len: int = 2048, gpu_mem: float = 0.85, hf_batch: int = 8):
        self.kind, self.model_name, self.seed, self.hf_batch = kind, model, seed, hf_batch
        set_seed(seed)
        if kind == "dummy":
            self.tok = None
            self._rng = random.Random(seed)
            return
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        if kind == "vllm":
            from vllm import LLM
            self.llm = LLM(model=model, dtype="bfloat16", seed=seed, max_model_len=max_model_len,
                           gpu_memory_utilization=gpu_mem)
        elif kind == "hf":
            import torch
            from transformers import AutoModelForCausalLM
            self.device = pick_device()
            self.tok.padding_side = "left"
            self.model = AutoModelForCausalLM.from_pretrained(
                model, **dtype_kw(torch.float32 if self.device == "cpu" else torch.bfloat16)).to(self.device).eval()
            eos = self.model.generation_config.eos_token_id
            self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        else:
            raise ValueError(kind)

    # ---- 提示词
    def chat(self, user: str, system: str | None = None, thinking: bool = False, prefix: str = "") -> str:
        if self.kind == "dummy":
            return f"[SYS]{system or ''}[USER]{user}[THINK={int(thinking)}][ASSISTANT]{prefix}"
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=thinking)
        return s + prefix

    def n_tokens(self, text: str) -> int:
        if self.tok is None:
            return len(text) // 4
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    # ---- 生成
    def generate(self, prompts: list[str], n: int = 1, temperature: float = 0.0, top_p: float = 1.0,
                 max_tokens: int = 64) -> list[dict]:
        if not prompts:
            return []
        if self.kind == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=n, temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                                max_tokens=max_tokens)
            res = []
            for o in self.llm.generate(prompts, sp, use_tqdm=True):
                res.append({"n_in": len(o.prompt_token_ids),
                            "outs": [{"text": c.text, "n_tok": len(c.token_ids),
                                      "finish": c.finish_reason} for c in o.outputs]})
            return res
        if self.kind == "hf":
            return self._hf_generate(prompts, n, temperature, top_p, max_tokens)
        return [self._dummy_one(p, n, max_tokens) for p in prompts]

    def _hf_generate(self, prompts, n, temperature, top_p, max_tokens):
        import torch
        res = []
        for batch in chunks(prompts, self.hf_batch):
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            kw = dict(max_new_tokens=max_tokens, num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            kw.update(dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0
                      else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
            with torch.no_grad():
                out = self.model.generate(**enc, **kw)
            gen = out[:, enc["input_ids"].shape[1]:].tolist()
            n_in = enc["attention_mask"].sum(1).tolist()
            for b in range(len(batch)):
                outs = []
                for j in range(n):
                    ids = gen[b * n + j]
                    L = next((k for k, t in enumerate(ids) if t in self.eos_ids), None)
                    fin = "stop" if L is not None else "length"
                    L = len(ids) if L is None else L
                    outs.append({"text": self.tok.decode(ids[:L], skip_special_tokens=True),
                                 "n_tok": L, "finish": fin})
                res.append({"n_in": int(n_in[b]), "outs": outs})
        return res

    # ---- dummy：格式正确的随机输出
    _REASONS = {
        "up": ["Strong earnings beat expectations.", "Earnings exceeded analyst forecasts.",
               "New product launch boosts demand.", "盈利超预期。", "新产品带动需求。"],
        "down": ["Lawsuit raises legal risk.", "Regulators opened an investigation.",
                 "Weak guidance disappoints investors.", "监管调查带来风险。", "业绩指引疲弱。"],
        "unc": ["The news is ambiguous for the stock.", "Impact is unclear.", "影响不明确。"],
    }

    def _dummy_one(self, prompt, n, max_tokens):
        rng = random.Random(stable_hash(prompt) + self._rng.randint(0, 10**9))
        zh = "方向" in prompt or "股票名称" in prompt or "理由一" in prompt or "仅凭" in prompt
        outs = []
        for _ in range(n):
            if "Correlation" in prompt:
                txt = (f'{{"Correlation": {rng.randint(0, 10)}, "Duration": {rng.randint(0, 30)}, '
                       f'"Affected stocks": "X"}}') if rng.random() > 0.02 else "sorry"
            elif "理由一" in prompt:
                txt = "是" if rng.random() < 0.5 else "否"
            elif "Without any news" in prompt or "仅凭" in prompt:
                txt = rng.choice(["Up", "Down"] if not zh else ["涨", "跌"])
            else:
                d = rng.choices(["up", "down", "unc"], weights=[0.45, 0.35, 0.2])[0]
                word = {"up": ("Up", "涨"), "down": ("Down", "跌"), "unc": ("Uncertain", "不确定")}[d][zh]
                r = rng.choice(self._REASONS[d])
                txt = f"方向：{word}\n理由：{r}" if zh else f"Direction: {word}\nReason: {r}"
                if "[THINK=1]" in prompt:
                    txt = ("<think>\n" + "hmm " * rng.randint(50, 400) +
                           ("" if rng.random() < 0.05 else "</think>\n\n" + txt))
            ntok = min(max(1, len(txt) // 4), max_tokens)
            outs.append({"text": txt, "n_tok": ntok,
                         "finish": "length" if ("<think>" in txt and "</think>" not in txt) else "stop"})
        return {"n_in": len(prompt) // 4, "outs": outs}


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def add_backend_args(ap):
    ap.add_argument("--market", required=True, help="US / CN（测试用 FAKE_US / FAKE_CN）")
    ap.add_argument("--tag", default="main", help="输出子目录；测速用 speed")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（测速）")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "dummy"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=1024, help="每次送进后端的提示词条数（也是落盘间隔）")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    return ap


def make_backend(args) -> Backend:
    return Backend(args.backend, args.model, max_model_len=args.max_model_len, gpu_mem=args.gpu_mem)
