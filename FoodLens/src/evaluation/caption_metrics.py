"""图像描述指标：BLEU-4 / ROUGE-L / CIDEr-D / SPICE。

为什么不用 ``pycocoevalcap`` 直接算：那套实现需要 Java（SPICE）与额外的 tokenizer 依赖，
本地开发机与单测环境未必具备。这里给出前三个指标的**纯 Python 参考实现**，行为与论文定义一致
（BLEU 用 add-1 平滑、CIDEr-D 用 sigma=6 的高斯长度惩罚并 ×10），便于无 GPU、无 Java 的
环境跑通评测链路；SPICE 则通过 :class:`SpiceScorer` 在 Java 可用时调用官方 jar，
不可用时明确报错而不是返回 0——**不能让"环境缺失"变成"指标为零"**。

单参考限制（开题报告 2.2）：Food-500 Cap 每图仅 1 句参考，CIDEr 的 TF-IDF 共识前提被削弱。
因此接口允许 ``refs`` 传多句，但结果字典里会带上 ``num_references``，报告中必须标注。
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    "CiderD",
    "SpiceScorer",
    "bleu_n",
    "compute_caption_metrics",
    "rouge_l",
    "strip_special_tokens",
    "tokenize_caption",
]

LOGGER = logging.getLogger("foodlens.evaluation.caption")

_SPECIAL_PATTERN = re.compile(r"</?(?:start|end|pad|unk|s|/s)>|<\|?(?:start|end|pad|unk)\|?>")
_PUNCT_PATTERN = re.compile(r"[^a-z0-9' ]+")
_SPACE_PATTERN = re.compile(r"\s+")


def strip_special_tokens(text: str) -> str:
    """去掉 ``<start>/<end>/<pad>`` 等控制符号（报告 5.8：计算前统一去除）。"""
    return _SPECIAL_PATTERN.sub(" ", str(text))


def tokenize_caption(text: str) -> List[str]:
    """统一的分词：小写、去特殊符号与标点、压空白。"""
    cleaned = strip_special_tokens(text).lower()
    cleaned = _PUNCT_PATTERN.sub(" ", cleaned)
    return [token for token in _SPACE_PATTERN.sub(" ", cleaned).strip().split(" ") if token]


def _ngrams(tokens: Sequence[str], order: int) -> Counter:
    return Counter(tuple(tokens[index : index + order]) for index in range(len(tokens) - order + 1))


def bleu_n(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    max_order: int = 4,
    smooth: bool = True,
) -> Dict[str, float]:
    """语料级 BLEU-1..N。

    Parameters
    ----------
    predictions:
        预测句列表。
    references:
        与 ``predictions`` 等长的参考句列表（每条可含多句参考）。
    smooth:
        True 时对零计数 n-gram 加 1（NLTK method1），避免 4-gram 全零导致 BLEU-4 = 0。
        单参考条件下这一步对结论影响很大，报告里必须写明用了平滑。
    """
    if len(predictions) != len(references):
        raise ValueError("predictions 与 references 数量不一致")
    matches = [0] * max_order
    totals = [0] * max_order
    pred_len = 0
    ref_len = 0
    smoothed_hits = [0] * max_order

    for prediction, ref_group in zip(predictions, references):
        pred_tokens = tokenize_caption(prediction)
        ref_tokens_list = [tokenize_caption(ref) for ref in ref_group]
        if not ref_tokens_list:
            continue
        pred_len += len(pred_tokens)
        # 简短惩罚用“与预测长度最接近的参考长度”
        ref_len += min(
            (len(ref) for ref in ref_tokens_list), key=lambda length: (abs(length - len(pred_tokens)), length)
        )
        for order in range(1, max_order + 1):
            pred_counts = _ngrams(pred_tokens, order)
            max_ref_counts: Counter = Counter()
            for ref_tokens in ref_tokens_list:
                for gram, count in _ngrams(ref_tokens, order).items():
                    max_ref_counts[gram] = max(max_ref_counts[gram], count)
            hits = sum(min(count, max_ref_counts[gram]) for gram, count in pred_counts.items())
            total = max(sum(pred_counts.values()), 0)
            matches[order - 1] += hits
            totals[order - 1] += total
            smoothed_hits[order - 1] += hits if hits > 0 else (1 if smooth and total > 0 else 0)

    result: Dict[str, float] = {}
    log_sum = 0.0
    for order in range(1, max_order + 1):
        hits = smoothed_hits[order - 1] if smooth else matches[order - 1]
        total = totals[order - 1]
        precision = hits / total if total > 0 else 0.0
        result[f"BLEU-{order}"] = round(precision, 6)
        if precision > 0:
            log_sum += math.log(precision) / max_order
        else:
            log_sum = float("-inf")
            break
    if pred_len == 0:
        result[f"BLEU-{max_order}"] = 0.0
        return result
    brevity = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / max(pred_len, 1))
    bleu = 0.0 if log_sum == float("-inf") else brevity * math.exp(log_sum)
    result[f"BLEU-{max_order}"] = round(bleu, 6)
    result["bleu_brevity_penalty"] = round(brevity, 6)
    return result


def rouge_l(prediction: str, reference: str, beta: float = 1.0) -> Dict[str, float]:
    """单句 ROUGE-L（基于最长公共子序列的 P/R/F）。"""
    pred = tokenize_caption(prediction)
    ref = tokenize_caption(reference)
    if not pred or not ref:
        return {"ROUGE-L": 0.0, "rouge_l_precision": 0.0, "rouge_l_recall": 0.0}

    # 标准 LCS 动态规划（O(n·m)）
    previous = [0] * (len(ref) + 1)
    for token in pred:
        current = [0]
        for j, ref_token in enumerate(ref, start=1):
            if token == ref_token:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision + recall == 0:
        f_score = 0.0
    else:
        beta_sq = beta**2
        f_score = (1 + beta_sq) * precision * recall / (recall + beta_sq * precision)
    return {
        "ROUGE-L": round(f_score, 6),
        "rouge_l_precision": round(precision, 6),
        "rouge_l_recall": round(recall, 6),
    }


class CiderD:
    """CIDEr-D（Vedantam et al., 2015）。

    语料级计算：需要整批预测与参考一起算 document frequency，逐句算会得到不同的 idf，
    因此这个类必须一次性接收全部样本，不能逐条调用。
    """

    def __init__(self, n_orders: int = 4, sigma: float = 6.0) -> None:
        self.n_orders = int(n_orders)
        self.sigma = float(sigma)

    def _df(self, refs: Sequence[Sequence[str]]) -> List[Dict[tuple, int]]:
        """每个 n 阶的 document frequency。"""
        dfs: List[Dict[tuple, int]] = []
        for order in range(1, self.n_orders + 1):
            df: Dict[tuple, int] = {}
            for tokens in refs:
                for gram in _ngrams(tokens, order):
                    df[gram] = df.get(gram, 0) + 1
            dfs.append(df)
        return dfs

    def _vector(self, counts: Counter, df: Mapping[tuple, int], num_docs: int) -> Dict[tuple, float]:
        """tf-idf 向量并做 L2 归一化（CIDEr-D 的向量表示）。"""
        vector = {
            gram: count * math.log(max(num_docs / (df.get(gram, 0) + 1e-9), 1e-9) + 1e-9)
            for gram, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm <= 0:
            return {}
        return {gram: value / norm for gram, value in vector.items()}

    @staticmethod
    def _cosine(a: Mapping[tuple, float], b: Mapping[tuple, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(value * b.get(gram, 0.0) for gram, value in a.items())

    def compute_score(
        self, predictions: Sequence[str], references: Sequence[Sequence[str]]
    ) -> Dict[str, float]:
        """返回 ``{"CIDEr-D": x, "cider_d_1..4": ...}``（已 ×10，与官方一致）。"""
        if len(predictions) != len(references):
            raise ValueError("predictions 与 references 数量不一致")
        pred_tokens = [tokenize_caption(item) for item in predictions]
        ref_tokens = [[tokenize_caption(item) for item in group] for group in references]
        # document frequency 只统计参考句
        flat_refs = [tokens for group in ref_tokens for tokens in group]
        if not flat_refs:
            return {"CIDEr-D": 0.0}
        dfs = self._df(flat_refs)
        num_docs = len(flat_refs)

        per_sample_scores: List[float] = []
        order_scores = [0.0] * self.n_orders
        for index, tokens in enumerate(pred_tokens):
            if not tokens or not ref_tokens[index]:
                per_sample_scores.append(0.0)
                continue
            sample_order_scores: List[float] = []
            for order in range(1, self.n_orders + 1):
                df = dfs[order - 1]
                pred_vec = self._vector(_ngrams(tokens, order), df, num_docs)
                best = 0.0
                for ref in ref_tokens[index]:
                    ref_vec = self._vector(_ngrams(ref, order), df, num_docs)
                    similarity = self._cosine(pred_vec, ref_vec)
                    length_diff = abs(len(tokens) - len(ref))
                    penalty = (
                        1.0
                        if len(tokens) <= len(ref)
                        else math.exp(-(length_diff**2) / (2 * self.sigma**2))
                    )
                    best = max(best, similarity * penalty)
                sample_order_scores.append(best)
                order_scores[order - 1] += best
            per_sample_scores.append(sum(sample_order_scores) / self.n_orders * 10.0)

        count = max(len(predictions), 1)
        result = {"CIDEr-D": round(sum(per_sample_scores) / count, 6)}
        for order in range(1, self.n_orders + 1):
            result[f"cider_d_{order}"] = round(order_scores[order - 1] / count * 10.0, 6)
        return result


class SpiceScorer:
    """SPICE 的官方 jar 封装（需要 Java 运行时）。

    ``available()`` 为 False 时调用 ``score`` 会抛 ``RuntimeError``——报告的风险表里
    写明的降级方案是「用 BLEU-4 + ROUGE-L + CIDEr-D 三项满足下限并说明原因」，
    而不是伪造一个 SPICE 数值。
    """

    def __init__(
        self,
        java: str = "java",
        jar_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        timeout: int = 3600,
    ) -> None:
        self.java = java
        self.jar_path = Path(jar_path) if jar_path else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = int(timeout)

    def available(self) -> bool:
        """Java 是否可用（jar 路径是否配置由调用方决定）。"""
        try:
            completed = subprocess.run(
                [self.java, "-version"], capture_output=True, timeout=15, check=False
            )
            return completed.returncode == 0
        except (FileNotFoundError, subprocess.SubprocessError):
            return False

    def score(self, predictions: Mapping[str, str], references: Mapping[str, Sequence[str]]) -> Dict[str, float]:
        """调用官方 ``spice-1.0.jar`` 计算语料级 SPICE（= 逐图 f-score 的均值）。

        jar 的输入格式（peteanderson80/SPICE）：``[{"image_id": int, "test": "...", "refs": [...]}]``；
        输出是逐图的 ``{"image_id": ..., "scores": {"All": {"f", "pr", "re"}}}``，
        语料级 SPICE 取逐图 ``f`` 的均值——与 jar 自己在 stdout 打印的 f-score 一致（已实测核对）。
        """
        if not self.available():
            raise RuntimeError(
                "SPICE 不可用：未检测到 Java 运行时。按开题报告 5.12 的降级方案，"
                "使用 BLEU-4/ROUGE-L/CIDEr-D 三项指标并在结论中说明原因。"
            )
        if self.jar_path is None or not self.jar_path.is_file():
            raise RuntimeError(f"SPICE jar 不存在: {self.jar_path}")

        ids = [key for key in predictions if key in references]
        if not ids:
            raise ValueError("predictions 与 references 没有共同的 image_id")
        payload = [
            {
                "image_id": index,
                "test": strip_special_tokens(str(predictions[key])),
                "refs": [strip_special_tokens(str(item)) for item in references[key]],
            }
            for index, key in enumerate(ids)
        ]

        jar = self.jar_path
        with tempfile.TemporaryDirectory(prefix="spice_") as tmp:
            src = Path(tmp) / "input.json"
            dst = Path(tmp) / "output.json"
            with src.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            # 工作目录必须是 jar 所在目录，jar 靠相对路径找 lib/*.jar
            cmd = [self.java, "-Xmx4G", "-jar", str(jar), str(src), "-out", str(dst), "-silent"]
            if self.cache_dir is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cmd += ["-cache", str(self.cache_dir)]
            completed = subprocess.run(
                cmd, cwd=str(jar.parent), capture_output=True, text=True, timeout=self.timeout, check=False
            )
            if completed.returncode != 0 or not dst.is_file():
                LOGGER.warning("SPICE jar 输出:\n%s", (completed.stdout or "")[-800:])
                raise RuntimeError(
                    f"SPICE jar 执行失败（rc={completed.returncode}）: {(completed.stderr or '')[-600:]}"
                )
            parsed = json.loads(dst.read_text(encoding="utf-8"))

        scores = [
            float(item["scores"]["All"]["f"])
            for item in parsed
            if isinstance(item, dict) and item.get("scores", {}).get("All")
        ]
        if not scores:
            raise RuntimeError("SPICE 输出里没有 f-score（检查输入格式）")
        return {"SPICE": round(sum(scores) / len(scores), 6), "num_images": len(scores)}


def compute_caption_metrics(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    spice: Optional[SpiceScorer] = None,
    include_per_sample: bool = False,
) -> Dict[str, Any]:
    """汇总计算 BLEU-4 / ROUGE-L / CIDEr-D（SPICE 可选）。

    Parameters
    ----------
    predictions:
        ``{image_id: caption}``。
    references:
        ``{image_id: [reference, ...]}``；Food-500 Cap 每条只有 1 句。
    spice:
        传入 ``SpiceScorer`` 且环境可用时会追加 SPICE；不可用则记录 ``spice_unavailable``。
    """
    ids = [key for key in predictions if key in references]
    if not ids:
        raise ValueError("predictions 与 references 没有共同的 image_id")
    preds = [predictions[key] for key in ids]
    refs = [list(references[key]) for key in ids]

    metrics: Dict[str, Any] = {}
    bleu = bleu_n(preds, refs, max_order=4)
    metrics.update({key: value for key, value in bleu.items() if key.startswith("BLEU")})
    metrics["bleu_brevity_penalty"] = bleu.get("bleu_brevity_penalty", 0.0)

    rouge_scores = [rouge_l(pred, refs[index][0]) for index, pred in enumerate(preds)]
    metrics["ROUGE-L"] = round(sum(item["ROUGE-L"] for item in rouge_scores) / len(rouge_scores), 6)

    cider = CiderD().compute_score(preds, refs)
    metrics["CIDEr-D"] = cider["CIDEr-D"]

    metrics["SPICE"] = None
    if spice is not None:
        try:
            spice_scores = spice.score(dict(zip(ids, preds)), dict(zip(ids, refs)))
            metrics["SPICE"] = spice_scores.get("SPICE")
        except (RuntimeError, NotImplementedError) as exc:
            LOGGER.warning("SPICE 未计算: %s", exc)
            metrics["spice_error"] = str(exc)

    metrics["num_samples"] = len(ids)
    metrics["num_references"] = round(sum(len(item) for item in refs) / len(refs), 3)
    metrics["avg_prediction_length"] = round(
        sum(len(tokenize_caption(item)) for item in preds) / len(preds), 3
    )
    if include_per_sample:
        metrics["per_sample"] = [
            {
                "image_id": ids[index],
                "prediction": preds[index],
                "references": refs[index],
                "bleu4": bleu_n([preds[index]], [refs[index]])["BLEU-4"],
                "rouge_l": rouge_scores[index]["ROUGE-L"],
            }
            for index in range(len(ids))
        ]
    return metrics
