import torch.nn as nn


# project layers
class ImageProjector(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128], dropout=0.2):
        super().__init__()
        layers = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        self.projector = nn.Sequential(*layers)

    def forward(self, x):
        # 不要 squeeze!!
        return self.projector(x)


class TextProjector(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128], dropout=0.2):
        super().__init__()
        layers = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        self.projector = nn.Sequential(*layers)

    def forward(self, x):
        # 不要 squeeze!!
        return self.projector(x)


class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=[64], dropout=0.2):
        super().__init__()
        layers = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        # 最后一层输出 1
        layers.append(nn.Linear(in_dim, 1))

        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        # classifier 的最后输出才能 squeeze
        return self.classifier(x).squeeze(-1)
