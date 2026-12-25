"""Experiment 3: green-list watermark (Kirchenbauer et al., 2023) under evasion attacks.

Steps
  1. Generate 20 watermarked + 20 unwatermarked answers to the same prompts with Qwen2.5-0.5B-Instruct
     (gamma=0.25, delta=2.0, seed=20240601, sampling T=0.8, top-p=0.9).
  2. Watermark detection z-score on clean watermarked / unwatermarked texts and on HC3 human / ChatGPT texts.
  3. Attacks on watermarked texts:
       - rule humanizer at light / medium / strong (our tool)
       - prompt-based "de-AI" rewrite with Qwen
       - controlled random token substitution at p = 10%, 20%, 30%, 40%, 50% (z ~ z0*(1-p))
  4. Summaries: TPR at z>4, AUROC, mean z, mean semantic similarity.

Run: python -m src.experiments.exp3_watermark all --workers 4 --threads 4
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..common import DATA_PROC, RESULTS, read_jsonl, write_json, write_jsonl
from ..detectors.watermark import detect_z

WM_SEED = 20240601
GAMMA = 0.25
DELTA = 2.0
Z_THR = 4.0

PROMPTS = [
    "请用大约150字介绍一下中国的二十四节气。",
    "请用大约150字说明为什么天空是蓝色的。",
    "请用大约150字介绍一下光合作用的基本过程。",
    "请用大约150字讲讲如何养成良好的睡眠习惯。",
    "请用大约150字介绍一下唐朝的主要文化成就。",
    "请用大约150字解释什么是通货膨胀。",
    "请用大约150字说明运动对心理健康的好处。",
    "请用大约150字介绍一下人工智能在医疗领域的应用。",
    "请用大约150字解释为什么会有四季变化。",
    "请用大约150字谈谈读书的意义。",
    "请用大约150字介绍一下中国的茶文化。",
    "请用大约150字说明为什么要注意保护个人信息。",
    "请用大约150字解释一下什么是碳中和。",
    "请用大约150字介绍一位你熟悉的中国古代科学家。",
    "请用大约150字讲讲垃圾分类的好处。",
    "请用大约150字解释什么是区块链。",
    "请用大约150字说明为什么长期久坐不利于健康。",
    "请用大约150字介绍一下湿地的作用。",
    "请用大约150字谈谈网络谣言为什么容易传播。",
    "请用大约150字说明为什么学习一门外语很重要。",
]

GEN_PATH = RESULTS / "watermark_generations.jsonl"


def _init_worker(threads: int = 4):
    import torch

    torch.set_num_threads(threads)
    from ..lm import load_qwen

    _init_worker.tok, _init_worker.model = load_qwen()


def _gen_task(args) -> dict:
    idx, prompt, kind = args
    from ..detectors.watermark import generate_watermarked

    tok, model = _init_worker.tok, _init_worker.model
    messages = [
        {"role": "system", "content": "你是一个乐于助人的中文助手。"},
        {"role": "user", "content": prompt},
    ]
    t0 = time.time()
    if kind == "wm":
        text = generate_watermarked(tok, model, messages, max_new_tokens=170, watermark=True, gamma=GAMMA, delta=DELTA, seed=WM_SEED, temperature=0.8, top_p=0.9, prev_window=1)
    else:
        text = generate_watermarked(tok, model, messages, max_new_tokens=170, watermark=False, seed=WM_SEED + 1000 + idx, temperature=0.8, top_p=0.9, prev_window=1)
    return {"idx": idx, "kind": kind, "prompt": prompt, "text": text, "sec": round(time.time() - t0, 1)}


def _attack_task(args) -> dict:
    idx, text = args
    from ..lm import REWRITE_PROMPTS, _clean_generation, _render_chat

    import torch

    tok, model = _init_worker.tok, _init_worker.model
    prompt = _render_chat(
        tok,
        [
            {"role": "system", "content": "你是一名中文写作风格编辑。"},
            {"role": "user", "content": REWRITE_PROMPTS["deai"].format(text=text)},
        ],
    )
    inputs = tok(prompt, return_tensors="pt")
    torch.manual_seed(7)
    max_new = int(min(420, max(120, len(text) * 1.8 + 30)))
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.9, top_k=0, repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
    new = out[0, inputs["input_ids"].shape[1] :]
    return {"idx": idx, "text": _clean_generation(tok.decode(new, skip_special_tokens=True))}


def generate(n_prompts: int = 20, workers: int = 4, threads: int = 4) -> None:
    tasks = []
    for i, p in enumerate(PROMPTS[:n_prompts]):
        tasks.append((i, p, "wm"))
        tasks.append((i, p, "plain"))
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as ex:
        for k, res in enumerate(ex.map(_gen_task, tasks), 1):
            rows.append(res)
            print(f"gen {k}/{len(tasks)} {res['kind']} len={len(res['text'])} {res['sec']}s total {time.time()-t0:.0f}s", flush=True)
    write_jsonl(GEN_PATH, rows)


def _attack_humanizer(text: str, strength: str) -> str:
    from ..humanizer import humanize

    return humanize(text, strength, seed=42).text


def _random_substitute(text: str, p: float, seed: int = 0) -> str:
    """Replace each CJK character independently with a random frequent Chinese char with prob p."""
    rng = random.Random(seed)
    pool = list("的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实日军者意无力它与长把机十民第公此已工使情明性知全三又关点正业外将两高间由问很最重并物手应战向头文体政美相见被利什二等产或新己制身果加西斯月话合回特代内信表化老给世位次度门任常先海通教儿原东声提立及比员解水名真论处走义各入几口认条平系气题活尔更别打女变四神总何电数安少报才结反受目太量再感建务做接必场件计管期市直德资命山金指克许统区保至队形社便空决治展马科司五基眼书非则听白却界达光放强即像难且权思王象完设式色路记南品住告类求据程北边死张该交规万取拉格望觉术领共确传师观清今切院让识候带导争运笑飞风步改收根干造言联持组每济车亲极林服快办议往元英士证近失转夫令准布始怎呢存未远叫台单影具罗字爱击流备兵连调深商算质团集百需价花党华城石级整府离况亚请技际约示复病息究线似官火断精满支视消越器容照须九增研写称企八功吗包片史委乎查轻易早曾除农找装广显吧阿李标谈吃图念六引历首医局突专费号尽另周较注语仅考落青随选列武红响虽推势参希古众构房半节土投某案黑维革划敌致陈律足态护七兴派孩验责营星够章音跟志底站严巴例防族供效续施留讲型料终答紧黄绝奇察母京段依批群项故按河米围江织害斗双境客纪采举杀攻父苏密低朝友诉止细愿千值仍男钱破网热助倒育属坐帝限船脸职速刻乐否刚威毛状率甚独球般普怕弹校苦创假久错承印晚兰试股拿脑预谁益阳若哪微尼继送急血惊伤素药适波夜省初喜卫源食险待述陆习置居劳财环排福纳欢雷警获模充负云停木游龙树疑层冷洲冲射略范竟句室异激汉村哈策演简卡罪判担州静退既衣您宗积余痛检差富灵协角占配征修皮挥胜降阶审沉坚善妈刘读啊超免压银买皇养伊怀执副乱抗犯追帮宣佛岁航优怪香著田铁控税左右份穿艺背阵草脚概恶块顿敢守酒岛托央户烈洋哥索胡款靠评版宝座释景顾弟登货互付伯慢欧换闻危忙核暗姐介坏讨丽良序升监临亮露永呼味野架域沙掉括舰鱼杂误湾吉减编楚肯测败屋跑梦散温困剑渐封救贵枪缺楼县尚毫移娘朋画班智亦耳恩短掌恐遗固席松秘谢鲁遇康虑幸均销钟诗藏赶剧票损忽巨炮旧端探湖录叶春乡附吸予礼港雨呀板庭妇归睛饭额含顺输摇招婚脱补谓督毒油疗旅泽材灭逐莫笔亡鲜词圣择寻厂睡博勒烟授诺伦岸奥唐卖俄炸载洛健堂旁宫喝借君禁阴园谋宋避抓荣姑孙逃牙束跳顶玉镇雪午练迫爷篇肉嘴馆遍凡础洞卷坦牛宁纸诸训私庄祖丝翻暴森塔默握戏隐熟骨访弱蒙歌店鬼软典欲萨伙遭盘爸扩盖弄雄稳忘亿刺拥徒姆杨齐赛趣曲刀床迎冰虚玩析窗醒妻透购替塞努休虎扬途侵刑绿兄迅套贸毕唯谷轮库迹尤竞街促延震弃甲伟麻川申缓潜闪售灯针哲络抵朱埃抱鼓植纯夏忍页杰筑折郑贝尊吴秀混臣雅振染盛怒舞圆搞狂措姓残秋培迷诚宽宇猛摆梅毁伸摩盟末乃悲拍丁赵硬麦蒋操耶阻订彩抽赞魔纷沿喊违妹浪汇币丰蓝殊献桌啦瓦莱援译夺汽烧距裁偏符勇触课敬哭懂墙召罚侠厅拜巧侧韩冒债曼融惯享戴童犹乘挂奖绍厚纵障讯涉彻刊丈爆乌役描洗玛患妙镜唱烦签仙彼弗症仿倾牌陷鸟轰咱菜闭奋庆撤泪茶疾缘播朗杜奶季丹狗尾仪偷奔珠虫驻孔宜艾桥淡翼恨繁寒伴叹旦愈潮粮缩罢聚径恰挑袋灰捕徐珍幕映裂泰隔启尖忠累炎暂估泛荒偿横拒忆孤鼻闹羊呆厉衡胞零穷舍码赫婆魂灾洪腿胆津俗辩胸晓劲贫仁偶辑邦恢赖圈摸仰润堆碰艇稍迟辆废净凶署壁御奉旋冬矿抬蛋晨伏吹鸡倍糊秦盾杯租骑乏隆诊奴摄丧污渡旗甘耐凭扎抢绪粗肩梁幻菲皆碎宙叔岩荡综爬荷悉蒂返井壮薄悄扫敏碍殖详迪矛霍允幅撒剩凯颗骂赏液番箱贴漫酸郎腰舒眉忧罢鼠敏")
    chars = list(text)
    for i, ch in enumerate(chars):
        if "\u4e00" <= ch <= "\u9fff" and rng.random() < p:
            chars[i] = rng.choice(pool)
    return "".join(chars)


def attacks(workers: int = 4, threads: int = 4, n_prompt_attack: int = 20) -> None:
    from ..humanizer import humanize

    gen = [r for r in read_jsonl(GEN_PATH) if r["kind"] == "wm"]
    gen = [r for r in gen if len(r["text"]) >= 40]
    gen = gen[:n_prompt_attack]
    out = []
    t0 = time.time()
    prompt_out: dict[int, str] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as ex:
        for k, res in enumerate(ex.map(_attack_task, [(r["idx"], r["text"]) for r in gen]), 1):
            prompt_out[res["idx"]] = res["text"]
            print(f"prompt attack {k}/{len(gen)} len={len(res['text'])} elapsed {time.time()-t0:.0f}s", flush=True)
    for r in gen:
        att = {
            "idx": r["idx"],
            "prompt": r["prompt"],
            "orig": r["text"],
            "h_light": humanize(r["text"], "light", seed=42).text,
            "h_medium": humanize(r["text"], "medium", seed=42).text,
            "h_strong": humanize(r["text"], "strong", seed=42).text,
            "prompt_deai": prompt_out.get(r["idx"], ""),
        }
        for p in (0.1, 0.2, 0.3, 0.4, 0.5):
            att[f"sub_{int(p*100)}"] = _random_substitute(r["text"], p, seed=r["idx"])
        out.append(att)
    write_jsonl(RESULTS / "watermark_attacks.jsonl", out)
    print("saved attacks", len(out))


def evaluate() -> dict:
    from ..lm import load_qwen

    tok, _ = load_qwen()
    gen = read_jsonl(GEN_PATH)
    plain = [r for r in gen if r["kind"] == "plain"]
    wm = [r for r in gen if r["kind"] == "wm"]
    res: dict = {"params": {"gamma": GAMMA, "delta": DELTA, "seed": WM_SEED, "z_threshold": Z_THR, "model": "Qwen2.5-0.5B-Instruct"}}

    def zstats(texts):
        zs = [detect_z(t, tok, gamma=GAMMA, seed=WM_SEED)["z"] for t in texts if len(t) > 10]
        zs = np.asarray(zs)
        return {
            "n": int(len(zs)),
            "mean_z": float(zs.mean()),
            "std_z": float(zs.std()),
            "median_z": float(np.median(zs)),
            "min_z": float(zs.min()),
            "max_z": float(zs.max()),
            "tpr_z4": float((zs > 4.0).mean()),
            "tpr_z3": float((zs > 3.0).mean()),
            "tpr_z2": float((zs > 2.0).mean()),
        }

    res["clean_watermarked"] = zstats([r["text"] for r in wm])
    res["clean_unwatermarked"] = zstats([r["text"] for r in plain])
    res["clean_watermarked"]["mean_chars"] = float(np.mean([len(r["text"]) for r in wm]))
    # FPR on real unwatermarked text corpora (HC3 test)
    test_rows = read_jsonl(DATA_PROC / "dataset_test.jsonl")
    res["hc3_human_test"] = zstats([r["text"] for r in test_rows if r["label"] == 0])
    res["hc3_chatgpt_test"] = zstats([r["text"] for r in test_rows if r["label"] == 1])

    # AUROC watermarked vs unwatermarked
    from sklearn.metrics import roc_auc_score

    z_pos = [detect_z(r["text"], tok, gamma=GAMMA, seed=WM_SEED)["z"] for r in wm]
    z_neg = [detect_z(r["text"], tok, gamma=GAMMA, seed=WM_SEED)["z"] for r in plain]
    res["auroc_wm_vs_plain"] = float(roc_auc_score([1] * len(z_pos) + [0] * len(z_neg), z_pos + z_neg))

    # attacks
    att = read_jsonl(RESULTS / "watermark_attacks.jsonl")
    from .exp2_evasion import similarity

    cols = ["orig", "h_light", "h_medium", "h_strong", "prompt_deai", "sub_10", "sub_20", "sub_30", "sub_40", "sub_50"]
    att_res = {}
    for c in cols:
        texts = [a[c] for a in att if a.get(c)]
        if not texts:
            continue
        st = zstats(texts)
        if c != "orig":
            sims = [similarity(a["orig"], a[c]) for a in att if a.get(c)]
            st["char2_cosine"] = float(np.mean([s["char2_cosine"] for s in sims]))
            st["length_ratio"] = float(np.mean([s["length_ratio"] for s in sims]))
        # paired z drop
        z0 = np.array([detect_z(a["orig"], tok, gamma=GAMMA, seed=WM_SEED)["z"] for a in att if a.get(c)])
        z1 = np.array([detect_z(a[c], tok, gamma=GAMMA, seed=WM_SEED)["z"] for a in att if a.get(c)])
        st["z_retention_ratio"] = float((z1 / np.maximum(z0, 1e-6)).mean())
        att_res[c] = st
    res["attacks"] = att_res
    write_json(RESULTS / "watermark_summary.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "attack", "evaluate", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.cmd in ("generate", "all"):
        generate(workers=args.workers, threads=args.threads)
    if args.cmd in ("attack", "all"):
        attacks(workers=args.workers, threads=args.threads)
    if args.cmd in ("evaluate", "all"):
        evaluate()
