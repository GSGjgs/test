"""Cross-model generalization: detect fresh outputs of a modern small LLM (Qwen2.5-0.5B-Instruct).

HC3's "AI" class is ChatGPT (2022). Here we generate 60 new answers with Qwen2.5-0.5B-Instruct
and test whether detectors trained / calibrated on HC3 still flag them (label = AI, out-of-domain).

Run:
  python -m src.experiments.exp_synth generate --workers 4 --threads 4
  python -m src.experiments.exp_synth evaluate --workers 7
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..common import RESULTS, SEED, read_jsonl, write_json, write_jsonl

SYNTH_PATH = RESULTS / "synth_qwen.jsonl"

PROMPTS: list[tuple[str, str]] = [
    ("baike", "请介绍一下什么是温室效应，150字左右。"),
    ("baike", "请介绍一下活字印刷术的发明过程和意义，150字左右。"),
    ("baike", "请解释什么是区块链，150字左右。"),
    ("baike", "请介绍一下长江的基本情况，150字左右。"),
    ("baike", "请解释什么是量子纠缠，150字左右。"),
    ("baike", "请介绍一下故宫的历史，150字左右。"),
    ("baike", "请解释什么是通货膨胀，150字左右。"),
    ("baike", "请介绍一下中国的传统节日端午节，150字左右。"),
    ("baike", "请解释什么是DNA复制，150字左右。"),
    ("baike", "请介绍一下太阳系八大行星，150字左右。"),
    ("open_qa", "为什么微波炉加热食物会不均匀？"),
    ("open_qa", "为什么有些人坐车会晕车？怎么缓解？"),
    ("open_qa", "新买的铁锅应该怎么开锅和保养？"),
    ("open_qa", "为什么冬天手机电量掉得特别快？"),
    ("open_qa", "煮鸡蛋总是破壳，有什么小技巧？"),
    ("open_qa", "为什么猫喜欢钻纸箱？"),
    ("open_qa", "怎么判断一条鱼新不新鲜？"),
    ("open_qa", "为什么下雨天睡觉特别香？"),
    ("open_qa", "刚装修完的房子怎么除甲醛比较有效？"),
    ("open_qa", "为什么有的人怎么吃都不胖？"),
    ("medicine", "高血压患者在日常生活中需要注意什么？"),
    ("medicine", "普通感冒和流感有什么区别？"),
    ("medicine", "长期熬夜对身体有哪些危害？"),
    ("medicine", "得了口腔溃疡应该怎么护理？"),
    ("medicine", "为什么要按时接种疫苗？"),
    ("medicine", "久坐对腰椎有什么影响？如何预防？"),
    ("medicine", "发烧的时候应该多喝水吗？为什么？"),
    ("medicine", "贫血的人日常饮食要注意什么？"),
    ("psychology", "什么是拖延症？如何克服拖延？"),
    ("psychology", "长期压力过大会带来哪些心理影响？"),
    ("psychology", "如何建立良好的学习习惯？"),
    ("psychology", "什么是认知偏差？能举几个例子吗？"),
    ("psychology", "怎样安慰一个心情低落的朋友？"),
    ("psychology", "为什么人们更容易记住没完成的事情？"),
    ("psychology", "内向的人在职场上有什么优势？"),
    ("psychology", "如何减少睡前刷手机的习惯？"),
    ("finance", "什么是基金定投？适合什么样的人？"),
    ("finance", "信用卡最低还款和分期还款有什么区别？"),
    ("finance", "年轻人应该怎样做基础的理财规划？"),
    ("finance", "什么是复利？能举例说明吗？"),
    ("finance", "家庭应急备用金应该留多少？"),
    ("finance", "股票和债券的主要区别是什么？"),
    ("finance", "如何看懂一只基金的费率？"),
    ("finance", "通货膨胀下普通人如何保护自己的购买力？"),
    ("law", "租房时签订合同需要注意哪些条款？"),
    ("law", "劳动合同里的试用期最长可以多久？"),
    ("law", "网购商品七天无理由退货的适用范围是什么？"),
    ("law", "遇到消费欺诈可以怎样维权？"),
    ("law", "写借条时应该注意哪些问题？"),
    ("law", "个人信息被泄露后应该怎么办？"),
    ("law", "邻居噪音扰民可以怎么处理？"),
    ("nlpcc_dbqa", "什么是人工智能？它有哪些主要应用领域？"),
    ("nlpcc_dbqa", "地球为什么会自转？"),
    ("nlpcc_dbqa", "为什么说水是生命之源？"),
    ("nlpcc_dbqa", "汉字经历了哪些主要的演变阶段？"),
    ("nlpcc_dbqa", "什么是光合作用？它对地球生态有什么意义？"),
    ("nlpcc_dbqa", "为什么在高山上煮饭不容易熟？"),
    ("nlpcc_dbqa", "丝绸之路有什么历史意义？"),
    ("nlpcc_dbqa", "为什么飞机能飞起来？"),
]


def _init(threads: int = 4):
    import torch

    torch.set_num_threads(threads)
    from ..lm import load_qwen

    _init.tok, _init.model = load_qwen()


def _task(args):
    idx, source, prompt = args
    from ..lm import qwen_chat

    text = qwen_chat(
        [{"role": "system", "content": "你是一个乐于助人的中文助手。请用120到220字具体回答，内容充实。"}, {"role": "user", "content": prompt}],
        max_new_tokens=300,
        temperature=0.8,
        top_p=0.9,
        seed=SEED + idx,
    )
    return {"id": f"Q{idx:03d}", "source": source, "prompt": prompt, "text": text, "n_chars": len(text)}


def generate(workers: int = 4, threads: int = 4) -> None:
    tasks = [(i, s, p) for i, (s, p) in enumerate(PROMPTS, 1)]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(threads,)) as ex:
        for k, res in enumerate(ex.map(_task, tasks), 1):
            rows.append(res)
            if k % 10 == 0 or k == len(tasks):
                print(f"synth {k}/{len(tasks)} elapsed {time.time()-t0:.0f}s len={res['n_chars']}", flush=True)
    rows = [r for r in rows if r["n_chars"] >= 50]
    write_jsonl(SYNTH_PATH, rows)
    print("saved", len(rows), "samples ->", SYNTH_PATH)


def evaluate(workers: int = 7) -> dict:
    from sklearn.metrics import roc_auc_score

    from ..detectors.score_all import score_texts, thresholds
    from ..features import extract_features

    synth = read_jsonl(SYNTH_PATH)
    df = score_texts([r["text"] for r in synth], workers=workers, use_neural=True, use_lm=True)
    df["id"] = [r["id"] for r in synth]
    df["source"] = [r["source"] for r in synth]
    df["n_chars"] = [r["n_chars"] for r in synth]
    df.to_csv(RESULTS / "synth_qwen_scores.csv", index=False, encoding="utf-8-sig")

    test = pd.read_csv(RESULTS / "test_all_scores.csv")
    human = test[test.label == 0]
    thr = thresholds()
    cols = {
        "stylometric_lr": ("score_stylo_lr", thr["stylo_lr"]),
        "perplexity_zeroshot": ("score_zeroshot", thr["zeroshot"]),
        "gltr_top10": ("score_gltr", thr["gltr_top10"]),
        "lm_feature_lr": ("score_lm_lr", thr["lm_lr"]),
        "neural_roberta": ("score_neural", thr["neural"]),
    }
    out = {"n_synth": int(len(df)), "per_detector": {}}
    for name, (col, t) in cols.items():
        out["per_detector"][name] = {
            "synth_mean": float(df[col].mean()),
            "hc3_human_mean": float(human[col].mean()),
            "hc3_chatgpt_mean": float(test[test.label == 1][col].mean()),
            "synth_detection_rate": float((df[col] > t).mean()),
            "auc_synth_vs_hc3human": float(roc_auc_score(np.r_[np.zeros(len(human)), np.ones(len(df))], np.r_[human[col].values, df[col].values])),
        }
    # feature drift on a few interpretable features
    feats = ["sent_len_cv", "sent_len_mean", "connective_rate", "ai_word_rate", "first_person_rate", "modal_particle_rate", "list_marker_rate", "ttr"]
    qf = pd.DataFrame([extract_features(t) for t in df["text"]])
    hf = pd.DataFrame([extract_features(t) for t in test[test.label == 0]["text"]])
    af = pd.DataFrame([extract_features(t) for t in test[test.label == 1]["text"]])
    out["feature_drift"] = {f: {"hc3_human": float(hf[f].mean()), "hc3_chatgpt": float(af[f].mean()), "qwen25_0.5b": float(qf[f].mean())} for f in feats}
    write_json(RESULTS / "synth_summary.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "evaluate", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.cmd in ("generate", "all"):
        generate(workers=args.workers, threads=args.threads)
    if args.cmd in ("evaluate", "all"):
        evaluate(workers=7)
