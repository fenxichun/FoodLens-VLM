"""模型结构与损失的测试：只验证形状、掩码语义与拼装规则。

全部用随机张量与 ``pretrained=False``，不下载任何权重、不需要 GPU、不需要数据集。
测试数据都是 ``torch.randn``，仅用于验证张量契约，不代表任何实验结果。
"""

from __future__ import annotations

import math

import pytest
import torch

from models.caption import CAPTION_MODELS
from models.caption.attention import AdditiveAttention, AttentionPooling
from models.caption.encoder import ResNetGridEncoder, ViTPatchEncoder, build_encoder, encoder_output
from models.caption.gru_decoder import GRUDecoder
from models.caption.transformer_decoder import (
    TransformerCaptionDecoder,
    sinusoidal_positional_encoding,
)
from models.nutrition.backbone import ResNet101Backbone
from models.nutrition.cnn_multitask import CNNMultiTaskNutrition
from models.nutrition.ingredient_head import IngredientHead
from models.nutrition.nutrition_head import NutritionHead
from models.nutrition.weight_head import WeightHead
from src.evaluation.json_metrics import validate_structure
from src.training.losses import (
    MultiTaskLoss,
    masked_bce_with_logits,
    masked_smooth_l1,
    sequence_cross_entropy,
)
from src.utils.config import load_config

torch.manual_seed(0)
torch.set_num_threads(2)


# --------------------------------------------------------------------------- #
# 编码器
# --------------------------------------------------------------------------- #
def test_resnet_grid_token_count() -> None:
    encoder = ResNetGridEncoder(pretrained=False)
    encoder.eval()
    with torch.no_grad():
        output = encoder(torch.randn(1, 3, 224, 224))
    # 224² 输入 → 7×7×2048，即 49 个 token（报告 5.2.1 更正后的结论）
    assert output["grid"].shape == (1, 49, 2048)
    assert output["global"].shape == (1, 2048)


def test_encoder_output_unifies_interfaces() -> None:
    encoder = ResNetGridEncoder(pretrained=False)
    encoder.eval()
    with torch.no_grad():
        unified = encoder_output(encoder, torch.randn(1, 3, 224, 224))
    assert set(unified) == {"memory", "global"}
    assert unified["memory"].shape[1] == 49


def test_vit_patch_encoder_separates_cls_and_patches() -> None:
    encoder = ViTPatchEncoder(pretrained=False)
    encoder.eval()
    with torch.no_grad():
        output = encoder(torch.randn(1, 3, 224, 224))
    # 196 个 patch + 1 个 CLS，两者分开返回（报告 5.2.2）
    assert output["patches"].shape == (1, 196, 768)
    assert output["cls"].shape == (1, 768)
    assert encoder.num_tokens == 196


def test_build_encoder_unknown_name() -> None:
    with pytest.raises(ValueError, match="未知编码器"):
        build_encoder("densenet")


def test_additive_attention_shapes() -> None:
    attention = AdditiveAttention(query_dim=64, feature_dim=128, attention_dim=32)
    context, weights = attention(torch.randn(2, 64), torch.randn(2, 49, 128))
    assert context.shape == (2, 128)
    assert weights.shape == (2, 49)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_attention_pooling_masked() -> None:
    pooling = AttentionPooling(32)
    tokens = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 5:] = False
    pooled, weights = pooling(tokens, mask=mask)
    assert pooled.shape == (2, 32)
    assert weights[0, 5:].sum().item() == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# 解码器
# --------------------------------------------------------------------------- #
def test_gru_decoder_teacher_forcing() -> None:
    decoder = GRUDecoder(vocab_size=20, feature_dim=64, embed_dim=16, hidden_dim=32, attention_dim=16, dropout=0.0)
    memory = torch.randn(2, 49, 64)
    global_feature = torch.randn(2, 64)
    captions = torch.randint(3, 20, (2, 6))
    output = decoder(memory, global_feature, captions)
    assert output["logits"].shape == (2, 5, 20)
    assert output["attention"].shape == (2, 5, 49)


def test_gru_decoder_greedy_and_beam() -> None:
    decoder = GRUDecoder(vocab_size=20, feature_dim=64, embed_dim=16, hidden_dim=32, attention_dim=16, dropout=0.0)
    decoder.eval()
    memory = torch.randn(2, 49, 64)
    global_feature = torch.randn(2, 64)
    greedy = decoder.sample(memory, global_feature, max_length=8, beam_size=1)
    beam = decoder.sample(memory, global_feature, max_length=8, beam_size=3)
    assert greedy["sequences"].shape[0] == 2
    assert beam["sequences"].shape[0] == 2
    assert greedy["sequences"][0, 0] == decoder.start_index


def test_sinusoidal_encoding_shape_and_periodicity() -> None:
    encoding = sinusoidal_positional_encoding(16, 8)
    assert encoding.shape == (1, 16, 8)
    # 位置 0：sin 部分为 0，cos 部分为 1（这就是标准正弦编码的定义）
    assert torch.allclose(encoding[0, 0, 0::2], torch.zeros(4))
    assert torch.allclose(encoding[0, 0, 1::2], torch.ones(4))


def test_transformer_decoder_forward_and_2d_pos() -> None:
    decoder = TransformerCaptionDecoder(
        vocab_size=20,
        encoder_dim=2048,
        encoder_tokens=49,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        encoder_2d_pos=True,
    )
    memory = torch.randn(2, 49, 2048)
    captions = torch.randint(3, 20, (2, 6))
    output = decoder(memory, captions)
    assert output["logits"].shape == (2, 5, 20)

    with pytest.raises(ValueError, match="token 数"):
        decoder.decode(torch.randn(2, 16, 2048), captions[:, :-1])


def test_transformer_2d_pos_requires_square_tokens() -> None:
    with pytest.raises(ValueError, match="完全平方"):
        TransformerCaptionDecoder(vocab_size=10, encoder_dim=64, encoder_tokens=50, d_model=32, nhead=4)


def test_transformer_beam_search_shape() -> None:
    decoder = TransformerCaptionDecoder(
        vocab_size=20,
        encoder_dim=64,
        encoder_tokens=16,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        encoder_2d_pos=True,
    )
    decoder.eval()
    output = decoder.sample(torch.randn(1, 16, 64), max_length=5, beam_size=2)
    assert output["sequences"].shape[0] == 1
    assert output["sequences"][0, 0] == decoder.start_index


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def test_unknown_labels_do_not_contribute() -> None:
    """-1 必须完全排除在损失之外：与只保留已知位的结果一致。"""
    logits = torch.randn(2, 5)
    labels = torch.tensor([[1.0, 0.0, -1.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0, 0.0]])
    loss_with_unknown = masked_bce_with_logits(logits, labels)

    labels_known = labels.clone()
    labels_known[labels_known < 0] = 0.0
    # 把未知位当作 0 会改变结果，说明掩码确实生效
    loss_all_zero = masked_bce_with_logits(logits, labels_known)
    assert loss_with_unknown != pytest.approx(loss_all_zero, rel=1e-6)

    # 手动只算已知位，与函数结果一致
    expected = 0.0
    for row in range(labels.shape[0]):
        for column in range(labels.shape[1]):
            if labels[row, column] < 0:
                continue
            target = labels[row, column]
            expected += torch.nn.functional.binary_cross_entropy_with_logits(
                logits[row, column], target, reduction="none"
            ).item()
    assert loss_with_unknown.item() == pytest.approx(expected / labels.shape[1], rel=1e-5)


def test_negative_weight_scales_negatives() -> None:
    logits = torch.zeros(1, 4)
    labels = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    full = masked_bce_with_logits(logits, labels, neg_weight=torch.tensor([1.0]))
    half = masked_bce_with_logits(logits, labels, neg_weight=torch.tensor([0.5]))
    assert half.item() < full.item()


def test_masked_smooth_l1_per_sample_mean() -> None:
    prediction = torch.zeros(2, 3)
    target = torch.tensor([[1.0, 1.0, 5.0], [2.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    loss = masked_smooth_l1(prediction, target, mask)
    # beta=1：|x|=1 → 0.5；|x|=2 → 2 - 0.5 = 1.5
    manual = (0.5 + 0.5) / 2 + 1.5 / 1
    assert loss.item() == pytest.approx(manual / 2, rel=1e-5)


def test_sequence_cross_entropy_ignores_padding() -> None:
    logits = torch.randn(1, 3, 10)
    targets = torch.tensor([[0, 4, 5]])  # 第一个位置是 pad → 被忽略
    loss = sequence_cross_entropy(logits, targets, pad_index=0)
    manual = torch.nn.functional.cross_entropy(logits[0, 1:], targets[0, 1:])
    assert loss.item() == pytest.approx(manual.item(), rel=1e-5)


def test_multitask_loss_modes() -> None:
    num_classes = 4
    predictions = {
        "cls_logits": torch.randn(2, num_classes),
        "weight_pred": torch.randn(2, num_classes),
        "nutrition_pred": torch.randn(2, 5),
    }
    batch = {
        "labels": torch.tensor([[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "neg_weight": torch.tensor([1.0, 0.7]),
        "weight_target": torch.rand(2, num_classes),
        "weight_mask": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "regression": torch.rand(2, 5),
        "regression_mask": torch.ones(2, 5),
        "coverage": torch.tensor([1.0, 0.7]),
    }
    for mode in ("soft", "all_negative", "full_only"):
        loss_module = MultiTaskLoss(num_classes=num_classes, neg_weight_mode=mode)
        loss, breakdown = loss_module(predictions, batch)
        assert torch.isfinite(loss)
        assert breakdown.total == pytest.approx(loss.item(), rel=1e-6)

    weighted = MultiTaskLoss(num_classes=num_classes, coverage_weighted_total=True)
    loss_weighted, _ = weighted(predictions, batch)
    assert torch.isfinite(loss_weighted)


def test_multitask_loss_rejects_bad_shape() -> None:
    loss_module = MultiTaskLoss(num_classes=4)
    with pytest.raises(ValueError):
        masked_bce_with_logits(torch.randn(2, 4), torch.randn(2, 5))


# --------------------------------------------------------------------------- #
# 模型 I：三分支 + JSON 拼装
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def nutrition_model() -> CNNMultiTaskNutrition:
    class_names = [f"class_{index}" for index in range(8)]
    backbone = ResNet101Backbone(pretrained=False, out_dim=64)
    model = CNNMultiTaskNutrition(
        backbone=backbone,
        ingredient_head=IngredientHead(num_classes=8, in_dim=64, dropout=0.0),
        weight_head=WeightHead(num_classes=8, in_dim=64, hidden_dim=32, dropout=0.0),
        nutrition_head=NutritionHead(in_dim=64, hidden_dim=32, dropout=0.0),
        class_names=class_names,
        threshold=0.5,
    )
    model.eval()
    return model


def test_multitask_forward_shapes(nutrition_model: CNNMultiTaskNutrition) -> None:
    with torch.no_grad():
        output = nutrition_model(torch.randn(2, 3, 224, 224))
    assert output["cls_logits"].shape == (2, 8)
    assert output["weight_pred"].shape == (2, 8)
    assert output["nutrition_pred"].shape == (2, 5)
    assert output["attention"].shape == (2, 49)


def test_assemble_json_is_schema_valid(nutrition_model: CNNMultiTaskNutrition) -> None:
    torch.manual_seed(1)
    cls_logits = torch.tensor([5.0, -5.0, 5.0, -5.0, -5.0, -5.0, -5.0, -5.0])
    weight_log = torch.full((8,), math.log1p(50.0))
    nutrition_pred = torch.tensor([math.log1p(300.0), math.log1p(500.0), 20.0, 10.0, 40.0])
    result = nutrition_model.assemble_json(cls_logits, weight_log, nutrition_pred)
    payload = result["json"]

    assert [item["name"] for item in payload["items"]] == ["class_0", "class_2"]  # 字母序
    assert payload["total_weight_g"] == pytest.approx(300.0, rel=1e-4)
    assert payload["protein_g"] == pytest.approx(20.0, rel=1e-4)
    validation = validate_structure(payload)
    assert validation["valid"], validation["errors"]
    diagnostics = result["diagnostics"]
    assert diagnostics["num_items"] == 2
    # 分支③ 的总重与 Σ分支② 重量不强制相等，只记录偏差
    assert diagnostics["sum_vs_total_relative_error"] is not None


def test_assemble_json_falls_back_to_top1(nutrition_model: CNNMultiTaskNutrition) -> None:
    # 所有类都远低于阈值 → 必须至少输出概率最高的一个，并记录 fallback
    cls_logits = torch.full((8,), -10.0)
    cls_logits[3] = -9.0
    weight_log = torch.zeros(8)
    nutrition_pred = torch.zeros(5)
    result = nutrition_model.assemble_json(cls_logits, weight_log, nutrition_pred, threshold=0.99)
    assert len(result["json"]["items"]) == 1
    assert result["json"]["items"][0]["name"] == "class_3"
    assert result["diagnostics"]["fallback_top1"] is True


def test_weight_head_to_grams_clipped() -> None:
    log_weights = torch.tensor([0.0, 20.0])
    grams = WeightHead.to_grams(log_weights)
    assert grams[0].item() == pytest.approx(0.0, abs=1e-6)
    assert grams[1].item() <= 3200.0


def test_nutrition_head_restores_original_space() -> None:
    head = NutritionHead(in_dim=8, hidden_dim=8, log_targets=(True, True, False, False, False))
    predictions = torch.zeros(1, 5)
    predictions[0, 0] = math.log1p(250.0)
    predictions[0, 1] = math.log1p(600.0)
    predictions[0, 2] = 12.0
    restored = head.to_original_space(predictions)
    assert restored[0, 0].item() == pytest.approx(250.0, rel=1e-4)
    assert restored[0, 1].item() == pytest.approx(600.0, rel=1e-4)
    assert restored[0, 2].item() == pytest.approx(12.0)


# --------------------------------------------------------------------------- #
# 三种结构的配置装配（同时验证"训练入口能正确读取配置"）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model_name", sorted(CAPTION_MODELS))
def test_caption_models_build_from_config_and_share_interface(project_root, model_name: str) -> None:
    """结构 A / B1 / B2 必须能从各自的 YAML 构建，且 forward/generate 接口一致。"""
    config = load_config(
        project_root / "configs" / "caption" / f"{model_name}.yaml",
        overrides={"model.encoder.pretrained": False},  # 不下载 ImageNet 权重
    )
    model = CAPTION_MODELS[model_name].from_config(config, vocab_size=12).eval()

    images = torch.randn(1, 3, 224, 224)
    captions = torch.randint(3, 12, (1, 5))
    with torch.no_grad():
        output = model(images, captions)
    assert output["logits"].shape == (1, 4, 12)

    with torch.no_grad():
        generated = model.generate(images, max_length=4, beam_size=1)
    assert generated["sequences"].shape[0] == 1
    assert int(generated["sequences"][0, 0]) == int(config.get_path("model.start_index"))


def test_caption_config_rejects_wrong_encoder(project_root) -> None:
    """配置里写错编码器时必须拒绝，而不是静默按 ResNet 跑。"""
    config = load_config(
        project_root / "configs" / "caption" / "resnet_gru.yaml",
        overrides={"model.encoder.pretrained": False, "model.encoder.name": "vit_b16"},
    )
    with pytest.raises(ValueError, match="ResNet-101"):
        CAPTION_MODELS["resnet_gru"].from_config(config, vocab_size=12)


def test_resnet_token_count_scales_with_image_size() -> None:
    """E3 的 448 消融靠这个性质：token 数随分辨率变化，不能写死 49。"""
    assert ResNetGridEncoder(pretrained=False, image_size=224).num_tokens == 49
    assert ResNetGridEncoder(pretrained=False, image_size=448).num_tokens == 196
    with pytest.raises(ValueError, match="整除"):
        ResNetGridEncoder(pretrained=False, image_size=200)
