import torch
import torch.nn as nn
import numpy as np
import math


class ChannelSEBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) Attention Block for EEG Feature Maps.
    Adaptively recalibrates temporal-spatial filter responses across trials.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(2, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ELU(),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        weights = self.pool(x).view(b, c)
        weights = self.fc(weights).view(b, c, 1, 1)
        return x * weights


class EEGNet(nn.Module):
    """
    Compact Convolutional Neural Network with Squeeze-and-Excitation (SE) Attention
    for EEG Motor Imagery Classification.
    Reference: Lawhern et al., 2018 (EEGNet) + Hu et al., 2018 (SE-Attention).
    """
    def __init__(
        self,
        channels: int = 64,
        samples: int = 480,
        num_classes: int = 2,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.25,
        use_se_attention: bool = True
    ):
        super(EEGNet, self).__init__()
        self.use_se_attention = use_se_attention

        # Block 1: Temporal & Depthwise Spatial Convolutions
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1)
        
        # Depthwise Spatial Convolution (learns spatial filter weights per electrode)
        self.depthwiseConv = nn.Conv2d(F1, F1 * D, (channels, 1), groups=F1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(F1 * D)
        self.elu = nn.ELU()
        self.pooling1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)

        # Block 2: Separable Convolution (Temporal + Pointwise)
        self.separableConv = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        )
        self.batchnorm3 = nn.BatchNorm2d(F2)
        self.se_block = ChannelSEBlock(F2, reduction=4) if use_se_attention else nn.Identity()
        self.pooling2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)

        # Calculate flattened features shape dynamically
        flattened_size = F2 * (samples // 32)
        
        # Classification Head
        self.classifier = nn.Linear(flattened_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input Shape: (Batch, 1, Channels, Time_Samples)
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.depthwiseConv(x)
        x = self.batchnorm2(x)
        x = self.elu(x)
        x = self.pooling1(x)
        x = self.dropout1(x)

        x = self.separableConv(x)
        x = self.batchnorm3(x)
        x = self.elu(x)
        x = self.se_block(x)
        x = self.pooling2(x)
        x = self.dropout2(x)

        x = x.flatten(start_dim=1)
        out = self.classifier(x)
        return out

    def adapt_batchnorm_online(self, x: torch.Tensor, momentum: float = 0.05):
        """
        Adaptive Online Test-Time Calibration (Zero-Click AdaBN).
        Updates the running mean and variance of BatchNorm layers on incoming
        unlabeled test trials to counteract electrode gel drying, impedance shifts,
        and inter-subject domain drift, without updating any model weights.
        """
        # Save previous training state
        was_training = self.training

        # Put ONLY BatchNorm layers in training mode to update statistics; keep dropout off
        self.eval()
        for m in [self.batchnorm1, self.batchnorm2, self.batchnorm3]:
            m.train()
            m.momentum = momentum

        with torch.no_grad():
            _ = self.forward(x)

        # Restore evaluation state
        if not was_training:
            self.eval()

    def enable_mc_dropout(self, enable: bool = True):
        """
        Toggles Monte Carlo Dropout by placing only dropout layers into train mode.
        """
        if enable:
            self.eval()
            self.dropout1.train()
            self.dropout2.train()
        else:
            self.eval()

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        temperature: float = 1.0,
        confidence_threshold: float = 0.72,
        mc_samples: int = 0,
        adapt_bn: bool = False,
        bn_momentum: float = 0.05
    ) -> dict:
        """
        Uncertainty-Aware 'Abstain / Idle State' Inference (3-Class Operational BCI).
        
        Evaluates input tensor x of shape (1, 1, 64, 480) or (B, 1, 64, 480).
        If max softmax probability < confidence_threshold, the model rejects forced
        binary prediction and outputs 'IDLE / UNCERTAIN' (class_id: -1).
        
        Optionally performs Monte Carlo Dropout sampling (epistemic uncertainty)
        and zero-click online AdaBN calibration.
        """
        if adapt_bn:
            self.adapt_batchnorm_online(x, momentum=bn_momentum)

        class_map = {0: "Left Hand", 1: "Right Hand"}

        with torch.no_grad():
            if mc_samples > 1:
                # Monte Carlo Dropout for epistemic uncertainty estimation
                self.enable_mc_dropout(True)
                sample_probs = []
                for _ in range(mc_samples):
                    logits = self.forward(x) / max(1e-4, temperature)
                    probs = torch.softmax(logits, dim=1)
                    sample_probs.append(probs)
                self.enable_mc_dropout(False)

                stacked = torch.stack(sample_probs, dim=0) # (M, B, C)
                mean_probs = torch.mean(stacked, dim=0).squeeze(0) # (C,)
                mc_std = torch.std(stacked, dim=0).squeeze(0) # (C,)
                epistemic_uncertainty = float(torch.mean(mc_std).item())
                probs_vec = mean_probs
            else:
                self.eval()
                logits = self.forward(x) / max(1e-4, temperature)
                probs_vec = torch.softmax(logits, dim=1).squeeze(0)
                epistemic_uncertainty = 0.0

            p0 = float(probs_vec[0].item())
            p1 = float(probs_vec[1].item())
            max_p = max(p0, p1)
            argmax_cls = 0 if p0 >= p1 else 1

            # Predictive entropy: H(P) in [0, 1] for 2 classes
            eps = 1e-12
            entropy = float(-(p0 * np.log2(p0 + eps) + p1 * np.log2(p1 + eps)))

            # Uncertainty-Aware Abstain Gate (3-Class Logic)
            if max_p < confidence_threshold:
                status = "idle_or_uncertain"
                prediction = "IDLE / UNCERTAIN"
                class_id = -1
                is_abstain = True
            else:
                status = "confident"
                prediction = class_map[argmax_cls]
                class_id = argmax_cls
                is_abstain = False

        return {
            "prediction": prediction,
            "class_id": class_id,
            "is_abstain": is_abstain,
            "status": status,
            "confidence": round(max_p, 4),
            "predictive_entropy": round(entropy, 4),
            "epistemic_uncertainty": round(epistemic_uncertainty, 4),
            "probabilities": {
                "Left Hand": round(p0, 4),
                "Right Hand": round(p1, 4)
            }
        }


if __name__ == "__main__":
    # Test forward pass with dummy input matching Phase 2 tensor dimensions
    dummy_input = torch.randn(8, 1, 64, 480)
    model = EEGNet(channels=64, samples=480, num_classes=2)
    output = model(dummy_input)
    
    print("\n================ EEGNET MODEL INITIALIZED ================")
    print(f"Input Shape:        {dummy_input.shape}")
    print(f"Output Shape:       {output.shape} -> (Batch Size, Num Classes)")
    print(f"Total Parameters:   {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("==========================================================\n")