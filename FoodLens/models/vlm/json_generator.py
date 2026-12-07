"""模型 II 的输出生成与 JSON 后处理。

开题报告 5.6 的五级流水线在这里拆成两段，原因是**后处理必须能脱离模型单测**：

* :class:`JsonGenerator` —— 提示词、调用 ``model.generate``、切掉 prompt 部分；
* :class:`JsonPostProcessor` —— 括号配平 → ``json.loads`` → 正则兜底 → 结构校验 →
  数值裁剪 → 闭集映射（编辑距离 0.85）→ 宏量营养素一致性检查。

把它们分开之后，``tests/test_json_generator.py`` 可以在没有 GPU、没有权重的情况下
验证"模型输出带解释文字 / 带代码围栏 / 名字拼错 / 数值越界"这些真实失败模式。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from src.evaluation.json_metrics import (
    check_macro_consistency,
    clip_numeric,
    closed_set_map,
    parse_model_output,
    validate_structure,
)

__all__ = ["DEFAULT_SCHEMA_TEXT", "JsonGenerator", "JsonPostProcessor"]

LOGGER = logging.getLogger("foodlens.models.vlm.json_generator")

DEFAULT_SCHEMA_TEXT = """{
  "items": [{"name": "<ingredient name from the closed set>", "weight_g": <number>}],
  "total_weight_g": <number>,
  "total_calories_kcal": <number>,
  "protein_g": <number>,
  "fat_g": <number>,
  "carbohydrate_g": <number>
}"""


def _default_instruction() -> str:
    """默认指令：强调"只输出 JSON"与闭集名称约束。"""
    return (
        "You are a nutrition assistant. Given one food image, output a single JSON object "
        "following the schema below. Use only ingredient names from the provided closed set. "
        "Only output JSON, no explanation."
    )


class JsonPostProcessor:
    """把模型原始文本变成可信的 JSON 结构，并记录每一级失败。

    Parameters
    ----------
    class_names:
        闭集类名（158 类）。
    match_threshold:
        名称匹配的编辑距离阈值（0.85）。
    macro_tolerance:
        ``4P+9F+4C`` 与热量的允许相对偏差（0.30）。
    """

    def __init__(
        self,
        class_names: Sequence[str],
        match_threshold: float = 0.85,
        macro_tolerance: float = 0.30,
    ) -> None:
        self.class_names = list(class_names)
        self.match_threshold = float(match_threshold)
        self.macro_tolerance = float(macro_tolerance)

    def process(self, text: str, drop_unmatched: bool = True) -> Dict[str, Any]:
        """返回 ``{"payload": dict|None, "diagnostics": {...}}``。

        ``payload`` 为 None 表示解析失败；此时 ``diagnostics`` 里会有失败阶段与原因，
        调用方应把它计入"解析成功率"而不是当作零值样本。
        """
        parse = parse_model_output(text)
        diagnostics: Dict[str, Any] = {
            "stage": parse["stage"],
            "parse_error": parse["error"],
            "raw_length": parse["raw_length"],
        }
        payload = parse["parsed"]
        if payload is None:
            return {"payload": None, "diagnostics": diagnostics}

        structure = validate_structure(payload)
        diagnostics["structure_valid"] = structure["valid"]
        diagnostics["structure_errors"] = structure["errors"][:5]

        clipped = clip_numeric(payload)
        diagnostics["num_clipped"] = clipped["num_clipped"]
        diagnostics["clipped"] = clipped["clipped"][:10]
        fixed = clipped["payload"]

        items = fixed.get("items")
        if isinstance(items, list):
            names = [str(item.get("name")) for item in items if isinstance(item, Mapping) and item.get("name")]
            mapping_result = closed_set_map(names, self.class_names, threshold=self.match_threshold)
            diagnostics["closed_set_hit_rate"] = mapping_result["hit_rate"]
            diagnostics["unmatched_names"] = mapping_result["unmatched"][:10]
            if drop_unmatched:
                kept = []
                weights_by_name = {
                    str(item.get("name")): item.get("weight_g")
                    for item in items
                    if isinstance(item, Mapping)
                }
                for original, canonical, _ratio in mapping_result["mapped"]:
                    weight = weights_by_name.get(original)
                    if weight is None:
                        continue
                    kept.append({"name": canonical, "weight_g": weight})
                fixed["items"] = sorted(kept, key=lambda item: item["name"])

        consistency = check_macro_consistency(fixed, tolerance=self.macro_tolerance)
        diagnostics["macro_consistency"] = consistency

        total = fixed.get("total_weight_g")
        item_sum = sum(
            float(item.get("weight_g", 0.0))
            for item in fixed.get("items", [])
            if isinstance(item, Mapping) and isinstance(item.get("weight_g"), (int, float))
        )
        if isinstance(total, (int, float)) and float(total) > 0:
            diagnostics["sum_vs_total_relative_error"] = round(abs(item_sum - float(total)) / float(total), 4)
        diagnostics["num_items"] = len(fixed.get("items", []))
        return {"payload": fixed, "diagnostics": diagnostics}


class JsonGenerator:
    """Qwen2-VL 的生成封装（只做推理，训练见 ``lora_trainer``）。"""

    def __init__(
        self,
        model: Any,
        processor: Any,
        post_processor: JsonPostProcessor,
        instruction: str,
        max_new_tokens: int = 512,
        device: Optional[torch.device] = None,
        few_shots: Optional[Sequence[Dict[str, str]]] = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.post_processor = post_processor
        self.instruction = instruction
        self.max_new_tokens = int(max_new_tokens)
        self.device = device or next(model.parameters()).device
        self.few_shots = list(few_shots or [])

    @classmethod
    def from_config(
        cls, config: Any, model: Any, processor: Any, class_names: Sequence[str]
    ) -> "JsonGenerator":
        section = config.get_path("generation", {}) if hasattr(config, "get_path") else {}
        instruction = str(section.get("instruction", "")) or _default_instruction()
        return cls(
            model=model,
            processor=processor,
            post_processor=JsonPostProcessor(
                class_names,
                match_threshold=float(section.get("match_threshold", 0.85)),
                macro_tolerance=float(section.get("macro_tolerance", 0.30)),
            ),
            instruction=instruction,
            max_new_tokens=int(section.get("max_new_tokens", 512)),
            few_shots=section.get("few_shots"),
        )

    # -- 提示词 ----------------------------------------------------------- #
    def build_prompt(self) -> str:
        """拼提示词：严格 JSON 模板 + 少量示例 + "只输出 JSON"。"""
        parts = [self.instruction.strip(), "", "Output JSON schema:", DEFAULT_SCHEMA_TEXT]
        if self.few_shots:
            parts.append("")
            parts.append("Examples:")
            for index, example in enumerate(self.few_shots, start=1):
                parts.append(f"Example {index} input: {example.get('input', '')}")
                parts.append(f"Example {index} output: {example.get('output', '')}")
        return "\n".join(parts)

    def _messages(self) -> List[Dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": self.build_prompt()}],
            }
        ]

    # -- 生成 ------------------------------------------------------------- #
    @torch.no_grad()
    def generate(self, image: Any) -> Dict[str, Any]:
        """单图生成，返回原始文本与后处理结果。"""
        prompt_text = self.processor.apply_chat_template(
            self._messages(), tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt_text], images=[image], return_tensors="pt")
        inputs = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        prompt_length = inputs["input_ids"].shape[1]
        text = self.processor.batch_decode(
            generated[:, prompt_length:], skip_special_tokens=True
        )[0]
        processed = self.post_processor.process(text)
        return {"text": text, **processed}
