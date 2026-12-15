import json
import os
import torch
from src.models.eegnet import EEGNet

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def export_to_onnx(model_path=None, output_path=None):
    if model_path is None:
        model_path = os.path.join(BASE_DIR, "eegnet_checkpoint.pth")
    if output_path is None:
        output_path = os.path.join(BASE_DIR, "eegnet.onnx")

    meta_path = os.path.join(os.path.dirname(model_path), "eegnet_checkpoint.json")
    n_ch = 64
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            n_ch = int(json.load(f).get("channels", 64))
    model = EEGNet(channels=n_ch, samples=480, num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(1, 1, n_ch, 480)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['eeg_signal'],
        output_names=['logits'],
        dynamic_axes={
            'eeg_signal': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        }
    )
    print(f"Model exported successfully to '{output_path}'.")


if __name__ == "__main__":
    export_to_onnx()