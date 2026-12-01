"""Saving and loading pipeline outputs between the scripts."""
import os
import pickle

from .config import Config
from .data import MarketData
from .llm import LLM
from .agent import Trader


def setup(out_dir, need_llm=True):
    cfg = Config.load(out_dir)
    data = MarketData.load(cfg)
    llm = LLM(cfg) if need_llm else None
    return cfg, data, llm, (Trader(cfg, data, llm) if llm else None)


def dump(obj, cfg, name):
    with open(os.path.join(cfg.out_dir, name), "wb") as f:
        pickle.dump(obj, f)


def load(cfg, name):
    path = os.path.join(cfg.out_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline step first.")
    with open(path, "rb") as f:     # written by this pipeline only
        return pickle.load(f)
