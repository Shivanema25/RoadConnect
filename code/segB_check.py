"""Which input colours does extractor B need on pilot2 (raw16/8) tiles? Relaxed road-mask F1 vs GT."""
import glob, os, sys
import cv2, numpy as np, torch

R = os.path.expanduser("~/roadconnect")
sys.path.insert(0, os.path.join(R, "src", "extract"))
from train_extB import predict_full
import segmentation_models_pytorch as smp

state = torch.load(os.path.join(R, "extractors", "extB_deeplabv3p_r50.pth"), map_location="cpu", weights_only=False)
net = getattr(smp, state.get("arch", "DeepLabV3Plus"))(encoder_name=state.get("encoder", "resnet50"),
                                                       encoder_weights=None, classes=1)
net.load_state_dict(state["state_dict"])
net.eval().cuda()
s = 0.3 / state.get("gsd_m", 1.0)


def stretch(x, lo=2, hi=98):
    out, valid = np.zeros_like(x), x.sum(2) > 0
    for c in range(3):
        v = x[..., c][valid].astype(np.float32)
        a, b = np.percentile(v, (lo, hi)) if v.size else (0, 255)
        out[..., c] = np.clip((x[..., c].astype(np.float32) - a) / max(b - a, 1e-6) * 255, 0, 255)
    out[~valid] = 0
    return out


METHODS = {"as_is": lambda x: x, "stretch_p2_98": stretch,
           "x3": lambda x: np.clip(x.astype(np.int32) * 3, 0, 255).astype(np.uint8)}
ker = np.ones((27, 27), np.uint8)  # ~4 m tolerance
P = os.path.join(R, "data", "pilot2", "AOI_3_Paris")
res = {m: [] for m in METHODS}
for p in sorted(glob.glob(os.path.join(P, "rgb8", "*.png"))):
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(os.path.join(P, "mask_gt", os.path.basename(p)), 0) > 0
    H, W = gt.shape
    for m, fn in METHODS.items():
        x = fn(img)
        small = cv2.resize(x, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            prob = np.squeeze(np.asarray(predict_full(net, small, "cuda")))
        pred = cv2.resize((prob > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        rec = (gt & (cv2.dilate(pred.astype(np.uint8), ker) > 0)).sum() / max(gt.sum(), 1)
        prec = (pred & (cv2.dilate(gt.astype(np.uint8), ker) > 0)).sum() / max(pred.sum(), 1)
        res[m].append(2 * prec * rec / max(prec + rec, 1e-9))
print(f"{len(res['as_is'])} pilot2 tiles, extractor B relaxed road F1 (yesterday's B on its own images: ~0.60)")
for m, v in res.items():
    print(f"  {m:15} F1 {np.mean(v):.3f}")
