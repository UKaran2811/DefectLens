"""PatchCore-style baseline: ResNet18 patch features, random-subsampled memory bank."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18

class Detector:
    def __init__(self, size=448):
        self.size, self.bank, self.threshold = size, None, None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT).eval().to(self.device)
        self.tf = T.Compose([T.Resize((size, size)), T.ToTensor(),
                             T.Normalize([.485, .456, .406], [.229, .224, .225])])

    @torch.no_grad()
    def features(self, image):
        n = self.net
        x = self.tf(image.convert("RGB"))[None].to(self.device)
        a = n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))
        b = F.interpolate(n.layer3(a), size=a.shape[-2:], mode="bilinear")
        f = F.avg_pool2d(torch.cat([a, b], 1), 3, 1, 1)
        return f[0].flatten(1).T, a.shape[-2:]

    def fit(self, paths, max_bank=20000, seed=0):
        """Uses normal images only; 10% are held out to calibrate the threshold."""
        if len(paths) < 2:
            raise ValueError("Need at least 2 normal images")
        torch.manual_seed(seed)
        paths = [paths[i] for i in torch.randperm(len(paths))]
        hold = max(1, len(paths) // 10)
        per = max(1, max_bank // (len(paths) - hold))
        bank = []
        for p in paths[hold:]:
            f, _ = self.features(Image.open(p))
            bank.append(f[torch.randperm(len(f))[:per].to(f.device)].cpu())
        self.bank = torch.cat(bank)
        scores = [self.anomaly_map(Image.open(p)).max() for p in paths[:hold]]
        self.threshold = float(np.quantile(scores, 0.99))

    @torch.no_grad()
    def anomaly_map(self, image):
        f, (h, w) = self.features(image)
        bank = self.bank.to(self.device)
        d = torch.cat([torch.cdist(c, bank).min(1).values for c in f.split(1024)])
        m = F.interpolate(d.reshape(1, 1, h, w), size=(image.height, image.width), mode="bilinear")
        return gaussian_filter(m[0, 0].cpu().numpy(), 4)

    def save(self, path):
        torch.save({"bank": self.bank, "threshold": self.threshold, "size": self.size}, path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        d = cls(state["size"])
        d.bank, d.threshold = state["bank"], state["threshold"]
        return d
