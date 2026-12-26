import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import build_transforms, pretty  # noqa: E402


def test_pretty_label():
    assert pretty("Apple___Apple_scab") == "Apple - Apple scab"
    assert pretty("Cherry_(including_sour)___healthy") == "Cherry (including sour) - healthy"


def test_transforms_return_the_expected_shape():
    from PIL import Image

    train_tf, eval_tf = build_transforms(160)
    image = Image.new("RGB", (300, 240), color=(40, 120, 40))
    assert tuple(train_tf(image).shape) == (3, 160, 160)
    assert tuple(eval_tf(image).shape) == (3, 160, 160)


def test_committed_model_loads_and_predicts():
    from evaluate import load_model

    model_path = os.path.join("models", "plant_disease.pt")
    if not os.path.exists(model_path):
        pytest.skip("model file not present")
    model, classes, image_size = load_model(model_path)
    assert len(classes) == 15
    _, eval_tf = build_transforms(image_size)
    from PIL import Image

    tensor = eval_tf(Image.new("RGB", (200, 200), color=(30, 90, 30))).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    assert probs.shape[0] == 15
    assert abs(float(probs.sum()) - 1.0) < 1e-4


def test_predict_returns_sorted_probabilities():
    from predict import predict

    sample = os.path.join("data", "test", "Apple__Apple_scab", "0000.jpg")
    if not os.path.exists(sample):
        pytest.skip("test image not present")
    result = predict([sample], top_k=3)[0]
    probabilities = [row["probability"] for row in result["top"]]
    assert len(probabilities) == 3
    assert probabilities == sorted(probabilities, reverse=True)
