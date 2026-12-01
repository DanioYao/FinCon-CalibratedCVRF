"""OpenAI chat wrapper with a disk cache: every response is saved, so re-running never pays twice.

The cache key is sha256([model, temperature, messages, tag]); the tag separates otherwise-identical
prompts in different episodes and test runs. Keys match the original Colab notebook, so its
llm_cache.json can be copied into outputs/ to reproduce a run at no cost.
"""
import hashlib
import json
import os
import random
import threading
import time


class LLM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.cache = {}
        if os.path.exists(cfg.cache_path):
            with open(cfg.cache_path) as f:
                self.cache = json.load(f)
        self.calls = {"api": 0, "cached": 0}
        self.model_versions = set()
        self.client = None
        if not cfg.mock:
            if not os.environ.get("OPENAI_API_KEY"):
                self._load_key()
            from openai import OpenAI
            self.client = OpenAI()

    @staticmethod
    def _load_key():
        try:                                   # Google Colab: key stored under Secrets
            from google.colab import userdata
            os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
        except Exception:
            import getpass
            os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

    def save(self):
        with self.lock:
            os.makedirs(self.cfg.out_dir, exist_ok=True)
            tmp = self.cfg.cache_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.cache, f)
            os.replace(tmp, self.cfg.cache_path)

    def _mock(self, messages, key):
        rng = random.Random(key)
        n = self.cfg.n_rules
        if "risk-control component" in messages[0]["content"]:
            return {"analysis": "mock analysis",
                    "changes": [{"index": rng.randint(1, n), "new_rule": f"Mock rule {rng.randint(0, 999)}."}
                                for _ in range(n)]}
        if '"actions"' in messages[-1]["content"]:
            return {"actions": {s: rng.choice(["BUY", "SELL", "HOLD"]) for s in self.cfg.portfolio},
                    "reason": "mock"}
        return {"action": rng.choice(["BUY", "SELL", "HOLD"]), "reason": "mock"}

    def json(self, messages, temperature, tag):
        key = hashlib.sha256(json.dumps([self.cfg.model, temperature, messages, tag],
                                        sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.cache:
                self.calls["cached"] += 1
                if "_model" in self.cache[key]:
                    self.model_versions.add(self.cache[key]["_model"])
                return self.cache[key]
        if self.cfg.mock:
            out = self._mock(messages, key)
        else:
            for attempt in range(6):
                try:
                    resp = self.client.chat.completions.create(
                        model=self.cfg.model, messages=messages, temperature=temperature,
                        response_format={"type": "json_object"})
                    out = json.loads(resp.choices[0].message.content)
                    out["_model"] = resp.model
                    break
                except Exception as e:
                    wait = 2 ** attempt + random.random()
                    print(f"  LLM error ({type(e).__name__}), retrying in {wait:.0f}s")
                    time.sleep(wait)
            else:
                raise RuntimeError("LLM call failed 6 times")
        with self.lock:
            self.cache[key] = out
            self.calls["api"] += 1
            if "_model" in out:
                self.model_versions.add(out["_model"])
            n = self.calls["api"]
        if n % 200 == 0:
            self.save()
        return out
