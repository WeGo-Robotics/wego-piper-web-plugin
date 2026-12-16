#!/usr/bin/env python3
"""defm-probe — RealSense depth 를 DeFM 에 넣어 특징을 본다. 팔을 쓰지 않는다 (자기 화면 `ui: server`).

DeFM(ETH RSL, arXiv 2601.18923)은 depth 전용으로 사전학습한 DINOv2 식 인코더다. ACT 의 ResNet18 자리에
꽂을 후보(`defm_resnet18`, 같은 ResNet18 + BiFPN)가 있어서, 정책에 넣기 전에 **우리 depth 로** 특징이
쓸 만한지부터 본다.

## 무엇을 비교하나

같은 프레임을 세 인코더에 넣고 PCA(특징 → 3색)와 클릭 유사도(누른 점과 닮은 곳)를 나란히 그린다.

    DeFM            ← depth (미터로 되돌린 것)
    ImageNet R18    ← depth 회색조 그대로      — 지금 ACT 에 depth 카메라를 하나 더 넣으면 받는 것
    ImageNet R18    ← 컬러                     — 지금 ACT

기준 고정(ref) 뒤에는 PCA 색을 기준 프레임의 축으로 칠하고, 위치별 코사인 유사도 평균을 "기준 대비"로
보인다. 카메라·장면을 그대로 두고 조명만 바꾸면 컬러 쪽은 떨어지고 depth 쪽은 남아야 한다 — depth 를
넣는 이유를 숫자로 보는 자리다.

## 입력 되돌리기 — 정책이 받을 것과 같은 것을 본다

rsd 는 depth 를 `gray_linear` uint8 로 발행한다 (rs/piper_rs/depth.py): near..far → 0..254, 못 읽음 → 255.
데이터셋에 실리는 것도 이 uint8(을 h264 로 구운 것)이라, raw uint16 이 아니라 이걸 미터로 펴서 넣는다.

⚠ near/far 가 rsd 의 인코딩과 다르면 거리를 틀리게 편다 — 설정이 카메라의 depth-encoding 과 같아야 한다.
   플러그인 권한으로는 카메라 설정을 읽을 길이 없어 설정으로 받는다.
⚠ 255 를 0m 로 넣으면(`invalid: zero`) DeFM 의 상대 채널(이미지별 log min-max)이 0 에 끌려가 전부 한쪽으로
   눌린다. 라이브러리는 0 을 거르지 않는다 — 그래서 기본은 inpaint 다.

## defm/ 를 왜 들고 있나

pip `defm` 1.1.0 원본 그대로다(Apache-2.0, defm/LICENSE). pip 판은 `numpy<2` 를 걸어서 venv 에 깔면 시스템
numpy 2.x 를 가린다 — torch·cv2·piper_shm 이 그 numpy 로 돈다. 코드는 numpy 2 에서 그대로 돈다(실측).
`model_factory` 는 omegaconf 를 부르므로 쓰지 않고 같은 일을 `_build_defm` 이 yaml 로 한다.

    piper-plugin run plugins/defm-probe --camera depth=<depth 스트림> --camera color=<color 스트림>
        → http://127.0.0.1:8765/
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
# ⚠ 모듈 수준에 둔다 — `from __future__ import annotations` 라 FastAPI 가 `request: Request` 를 모듈
#   전역에서 찾는다. `_app()` 안에서 import 하면 못 찾아 본문 대신 쿼리 인자 `request` 를 요구한다(422)
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from piper_plugin import Plugin
from piper_plugin.ui import forwarded_prefix

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))       # 옆의 defm/

from defm import preprocess_depth_batch  # noqa: E402
from defm.models import vision_transformer as vits  # noqa: E402
from defm.models.resnet_bifpn import ResNetBiFPN  # noqa: E402

HF_REPO = "leggedrobotics/defm"
MODELS = ("defm_resnet18", "defm_vit_s14", "defm_vit_l14")
# ⚠ BiFPN 출력 중 살아 있는 것은 P4(1/16)뿐이다 — 증류 손실이 1/16 에만 걸렸다. P3·P5 는 위치마다 같은 값
#   (공간 분산 0, 실측)이라 뺐다. 나머지는 BiFPN 앞의 ResNet 단계 그대로다 — layer4 가 ACT 가 쓰는 자리
TAPS = ("P4", "layer2", "layer3", "layer4")
INVALID_MODES = ("inpaint", "far", "zero")

# rs/piper_rs/depth.py 의 계약 — 255 는 못 읽은 픽셀 전용, 유효 구간은 0..254
INVALID = 255
VALID_MAX = 254

# DeFM CNN 특징 지점 → 같은 해상도의 ImageNet ResNet18 층, 그리고 BiFPN 앞 단계의 defm 이름
IMAGENET_LAYER = {"P4": "layer3", "layer2": "layer2", "layer3": "layer3", "layer4": "layer4"}
DEFM_RAW = {"layer2": "P3", "layer3": "P4", "layer4": "P5"}     # forward_no_bifpn 의 dense_feats 키
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISP_W = 424            # 화면 패널 폭 — D435 depth 848 의 절반
# 좌표계가 둘이다: depth 와 컬러는 정렬돼 있지 않다(FOV 가 다르다). 클릭도 좌표계마다 따로 둔다
DEPTH_PANELS = ("depth", "filled", "pca_defm", "pca_gray", "sim_defm", "sim_gray")
COLOR_PANELS = ("color", "pca_rgb", "sim_rgb")
LABEL = {"defm": "DeFM", "gray": "회색조", "rgb": "컬러"}


# ── 입력 ──

def decode_depth(gray: np.ndarray, near_mm: float, far_mm: float, invalid_mode: str):
    """rsd 의 gray_linear uint8 (H, W) → (미터 float32, 못 읽은 마스크, 메운 uint8).

    메운 uint8 은 ImageNet 비교 쪽 입력이다 — 같은 메움을 거친 것을 넣어야 인코더만 다르다.
    `zero` 는 메우지 않는다: DeFM 에는 0m, 회색조에는 255 그대로(지금 ACT 가 받는 것).
    """
    invalid = gray == INVALID
    filled = gray
    if invalid.any():
        if invalid_mode == "inpaint":
            filled = cv2.inpaint(gray, invalid.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        elif invalid_mode == "far":
            filled = np.where(invalid, VALID_MAX, gray).astype(np.uint8)
    meters = (near_mm + filled.astype(np.float32) / VALID_MAX * (far_mm - near_mm)) / 1000.0
    if invalid_mode == "zero":
        meters[invalid] = 0.0
    return meters, invalid, filled


def input_size(h: int, w: int, input_h: int, multiple: int) -> tuple[int, int]:
    """비율을 지키며 높이를 `input_h` 로, 양 변을 `multiple` 의 배수로 (CNN 32, ViT 14)."""
    th = max(multiple, round(input_h / multiple) * multiple)
    tw = max(multiple, round(input_h * w / h / multiple) * multiple)
    return th, tw


# ── PCA · 유사도 (torch, 장치 위에서) ──

def pca_basis(x: torch.Tensor) -> dict:
    """(N, C) → 주성분 3개와 칠할 범위. 공분산 고유분해라 결정적이다(무작위 SVD 는 프레임마다 색이 튄다)."""
    mean = x.mean(0)
    xc = x - mean
    cov = xc.T @ xc / max(1, x.shape[0] - 1)
    _, evecs = torch.linalg.eigh(cov)
    comps = evecs[:, -3:].flip(1)
    proj = xc @ comps
    # 고유벡터의 부호는 임의다 — 투영의 왜도가 양이 되게 맞춰 프레임 사이에 색이 뒤집히지 않게 한다
    sign = torch.sign((proj ** 3).sum(0))
    sign[sign == 0] = 1
    comps, proj = comps * sign, proj * sign
    return {"mean": mean, "comps": comps, "var": float(proj[:, 0].var()),
            "lo": torch.quantile(proj, 0.02, dim=0), "hi": torch.quantile(proj, 0.98, dim=0)}


# 첫 주성분 분산이 이보다 작으면 위치마다 같은 특징이다 — 칠하면 범위가 0 이라 새까맣게 나온다
FLAT_VAR = 1e-8


def pca_project(x: torch.Tensor, basis: dict) -> np.ndarray:
    p = (x - basis["mean"]) @ basis["comps"]
    p = (p - basis["lo"]) / (basis["hi"] - basis["lo"]).clamp_min(1e-6)
    return p.clamp(0, 1).cpu().numpy()


def similarity(feat_n: torch.Tensor, fx: float, fy: float) -> np.ndarray:
    """정규화된 (h, w, C) 특징에서 (fx, fy)(0~1) 칸과의 코사인 유사도 (h, w)."""
    h, w, _ = feat_n.shape
    q = feat_n[min(h - 1, int(fy * h)), min(w - 1, int(fx * w))]
    return (feat_n @ q).cpu().numpy()


# ── 그리기 ──

def _fit(img: np.ndarray, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (DISP_W, round(h * DISP_W / w)), interpolation=interp)


def draw_pca(rgb01: np.ndarray, h: int, w: int) -> np.ndarray:
    grid = (rgb01.reshape(h, w, 3) * 255).astype(np.uint8)[:, :, ::-1]
    # 칸을 그대로 보인다 — 매끈하게 늘리면 특징의 해상도를 실제보다 좋게 보이게 한다
    return _fit(grid, cv2.INTER_NEAREST)


def draw_flat(h: int, w: int) -> np.ndarray:
    img = np.full((max(1, round(h * DISP_W / w)), DISP_W, 3), 40, np.uint8)
    # cv2 글꼴은 한글을 못 그린다 — 이 패널만 영문
    cv2.putText(img, "flat features: same at every position", (12, img.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    return img


def draw_sim(sim: np.ndarray, under_bgr: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    """맵마다 최소~최대로 칠한다 — 모델마다 유사도 분포가 달라(ImageNet 은 ReLU 뒤라 전부 양수) 절대값은 못 견준다."""
    lo, hi = float(sim.min()), float(sim.max())
    s = ((sim - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    base = _fit(under_bgr)
    heat = cv2.resize(cv2.applyColorMap(s, cv2.COLORMAP_INFERNO), (base.shape[1], base.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    out = cv2.addWeighted(heat, 0.7, base, 0.3, 0)
    return mark(out, point)


def mark(img: np.ndarray, point: tuple[float, float] | None) -> np.ndarray:
    if point is None:
        return img
    h, w = img.shape[:2]
    c = (int(point[0] * w), int(point[1] * h))
    cv2.circle(img, c, 7, (0, 0, 0), 3)
    cv2.circle(img, c, 7, (255, 255, 0), 2)
    return img


def jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b""


# ── 인코더 ──

class Encoders:
    """모델은 처음 쓸 때 올리고 들고 있다 — 화면에서 모델을 바꿔 오가도 다시 받지 않는다."""

    def __init__(self, device: str, log) -> None:
        self.device = torch.device(device if device.startswith("cpu") or torch.cuda.is_available() else "cpu")
        self.log = log
        self._defm: dict[str, torch.nn.Module] = {}
        self._imagenet = None

    def _build_defm(self, name: str) -> torch.nn.Module:
        from huggingface_hub import hf_hub_download

        cfg = yaml.safe_load((HERE / "defm" / "configs" / f"{name}.yaml").read_text())
        if "vit" in cfg["arch"]:
            model = vits.__dict__[cfg["arch"]](
                img_size=cfg["global_crops_size"], patch_size=cfg["patch_size"], in_chans=cfg["in_chans"],
                init_values=cfg["layerscale"], ffn_layer=cfg["ffn_layer"], block_chunks=cfg["block_chunks"],
                qkv_bias=cfg["qkv_bias"], proj_bias=cfg["proj_bias"], ffn_bias=cfg["ffn_bias"],
                num_register_tokens=cfg["num_register_tokens"], interpolate_offset=cfg["interpolate_offset"],
                interpolate_antialias=cfg["interpolate_antialias"])
        else:
            model = ResNetBiFPN(backbone_name=cfg["arch"], out_channels=cfg["out_channels"], pretrained=False)
        sd = torch.load(hf_hub_download(HF_REPO, f"{name}.pth"), map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        # ⚠ 원본 로더는 strict=False 로 결과만 찍는다 — 빠진 키가 있으면 무작위 가중치로 도는 셈이라 막는다
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"{name}: 가중치에 없는 키 {len(missing)}개 (예: {missing[:3]})")
        if unexpected:
            self.log.warning("%s: 모델에 없는 키 %d개는 무시 (예: %s)", name, len(unexpected), unexpected[:3])
        return model.to(self.device).eval()

    def defm(self, name: str) -> torch.nn.Module:
        if name not in self._defm:
            self._defm[name] = self._build_defm(name)
        return self._defm[name]

    def imagenet(self):
        if self._imagenet is None:
            from torchvision.models import ResNet18_Weights, resnet18
            from torchvision.models.feature_extraction import create_feature_extractor

            # ACT 의 기본 백본과 같은 가중치 (lerobot ACTConfig.pretrained_backbone_weights)
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self._imagenet = create_feature_extractor(
                net, return_nodes={"layer2": "layer2", "layer3": "layer3", "layer4": "layer4"}).to(self.device).eval()
        return self._imagenet

    @torch.no_grad()
    def defm_features(self, meters: np.ndarray, name: str, tap: str, input_h: int) -> torch.Tensor:
        """미터 depth (H, W) → (h, w, C)."""
        vit = "vit" in name
        th, tw = input_size(*meters.shape, input_h, 14 if vit else 32)
        x = preprocess_depth_batch(meters[None], target_size=(th, tw), device=self.device)
        model = self.defm(name)
        if vit:
            tokens = model.forward_features(x)["x_norm_patchtokens"][0]
            return tokens.reshape(th // 14, tw // 14, -1)
        if tap == "P4":
            fmap = model(x)["dense_bifpn"]["P4"][0]
        else:
            fmap = model.forward_no_bifpn(x)["dense_feats"][DEFM_RAW[tap]][0]
        return fmap.permute(1, 2, 0)

    @torch.no_grad()
    def imagenet_features(self, rgb: np.ndarray, tap: str, input_h: int) -> torch.Tensor:
        """RGB uint8 (H, W, 3) → (h, w, C). 회색조 depth 도 3채널로 복제해 같은 길로 넣는다(데이터셋에 실리는 모양)."""
        th, tw = input_size(*rgb.shape[:2], input_h, 32)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        return self.imagenet()((x - mean) / std)[IMAGENET_LAYER[tap]][0].permute(1, 2, 0)


# ── 플러그인 ──

class DefmProbe(Plugin):
    def setup(self):
        c = self.config
        self.opts = {
            "model": c["model"] if c.get("model") in MODELS else MODELS[0],
            "tap": c["tap"] if c.get("tap") in TAPS else "P4",
            "invalid": c["invalid"] if c.get("invalid") in INVALID_MODES else "inpaint",
            "near_mm": float(c.get("near_mm", 150)),
            "far_mm": float(c.get("far_mm", 1200)),
            "input_h": int(c.get("input_h", 448)),
            "baseline": bool(c.get("baseline", True)),
        }
        self.enc = Encoders(str(c.get("device") or "cuda:0"), self.log)
        self.period = 1.0 / max(0.5, float(c.get("fps", 3)))
        self.has_color = bool(self.cameras.get("color"))
        self.lock = threading.Lock()
        self.points: dict[str, tuple[float, float] | None] = {"depth": None, "color": None}
        self.ref: dict[str, dict] = {}            # 인코더 이름 → {key, basis, feat}
        self.want: set[str] = set()               # 루프가 처리할 요청: ref_set · ref_clear · snapshot
        self.panels: dict[str, bytes] = {}
        self.latest: dict = {}                    # 스냅샷 재료 — 마지막 프레임의 원본
        self.stats: dict = {"seq": 0}
        self.serve_ui(self._app())

    # 화면·명령 — 둘 다 플래그만 세운다. 특징은 루프 스레드에만 있다
    def on_command(self, name, args):
        if name in ("ref_set", "ref_clear", "snapshot"):
            with self.lock:
                self.want.add(name)

    def loop(self):
        t0 = time.monotonic()
        got = self.camera("depth").read_new(timeout_s=2.0)
        if got is None:
            self.state(phase="깊이 프레임 없음 — 카메라 페이지에서 RealSense Depth 를 연결하세요")
            with self.lock:
                self.stats.update(phase="no_depth")
            return
        with self.lock:
            opts = dict(self.opts)
            points = dict(self.points)
            want, self.want = self.want, set()
        try:
            self._frame(got[0][:, :, 0], opts, points, want)
        except Exception as e:
            # 모델 받기 실패(오프라인 등)·장치 문제 — 화면에 사유를 남기고 잠시 뒤 다시
            self.log.exception("처리 실패: %s", e)
            self.state(phase=f"처리 실패: {e}")
            with self.lock:
                self.stats.update(phase="error", error=str(e))
            self.sleep(3.0)
            return
        self.sleep(max(0.0, self.period - (time.monotonic() - t0)))

    def _frame(self, gray, opts, points, want):
        if opts["model"] not in self.enc._defm:
            # ViT-L 은 처음이면 1.2GB 를 받는다 — 그동안 화면이 멈춘 것처럼 보이지 않게 양쪽에 알린다
            self.state(phase=f"모델 올리는 중 — {opts['model']} (처음이면 받는다)")
            with self.lock:
                self.stats.update(phase="loading", loading=opts["model"])
        meters, invalid, filled = decode_depth(gray, opts["near_mm"], opts["far_mm"], opts["invalid"])
        color = self.camera("color").latest() if self.has_color else None

        sync = self.enc.device.type == "cuda"
        t = time.perf_counter()
        feats = {"defm": self.enc.defm_features(meters, opts["model"], opts["tap"], opts["input_h"])}
        if sync:
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t) * 1000
        if opts["baseline"]:
            feats["gray"] = self.enc.imagenet_features(cv2.cvtColor(filled, cv2.COLOR_GRAY2RGB),
                                                       opts["tap"], opts["input_h"])
            if color is not None:
                feats["rgb"] = self.enc.imagenet_features(cv2.cvtColor(color, cv2.COLOR_BGR2RGB),
                                                          opts["tap"], opts["input_h"])
        # 같은 인코더라도 모델·지점이 바뀌면 기준이 무효다 — 열쇠로 가린다
        keys = {"defm": (opts["model"], opts["tap"] if "vit" not in opts["model"] else "patch"),
                "gray": ("imagenet", opts["tap"]), "rgb": ("imagenet", opts["tap"])}

        if "ref_clear" in want:
            self.ref = {}
        panels: dict[str, bytes] = {}
        stability: dict[str, float] = {}
        flat = {k: f.reshape(-1, f.shape[-1]).float() for k, f in feats.items()}
        normed = {k: F.normalize(f.float(), dim=-1) for k, f in feats.items()}
        if "ref_set" in want:
            self.ref = {k: {"key": keys[k], "basis": pca_basis(flat[k]), "feat": normed[k]} for k in feats}

        # 입력
        vis = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        vis[invalid] = 0
        panels["depth"] = jpeg(mark(_fit(vis), points["depth"]))
        filled_bgr = cv2.cvtColor(filled, cv2.COLOR_GRAY2BGR)
        panels["filled"] = jpeg(mark(_fit(filled_bgr), points["depth"]))
        if color is not None:
            panels["color"] = jpeg(mark(_fit(color), points["color"]))

        under = {"defm": filled_bgr, "gray": filled_bgr, "rgb": color}
        for k, f in feats.items():
            h, w, _ = f.shape
            ref = self.ref.get(k)
            if ref is not None and ref["key"] != keys[k]:
                ref = None
            basis = ref["basis"] if ref else pca_basis(flat[k])
            pca = draw_flat(h, w) if basis["var"] < FLAT_VAR else draw_pca(pca_project(flat[k], basis), h, w)
            panels[f"pca_{k}"] = jpeg(pca)
            if k == "defm":
                preview = pca
            if ref is not None and ref["feat"].shape == normed[k].shape:
                stability[k] = round(float((ref["feat"] * normed[k]).sum(-1).mean()), 3)
            point = points["color" if k == "rgb" else "depth"]
            if point is not None:
                panels[f"sim_{k}"] = jpeg(draw_sim(similarity(normed[k], *point), under[k], point))

        valid = ~invalid
        rng = ""
        if valid.any():
            mm = meters[valid] * 1000
            rng = f"{int(np.percentile(mm, 2))}~{int(np.percentile(mm, 98))}"
        invalid_pct = round(100.0 * float(invalid.mean()), 1)
        grids = {k: list(f.shape[:2]) for k, f in feats.items()}

        with self.lock:
            self.panels = panels
            self.latest = {"gray": gray, "meters": meters, "opts": opts}
            self.stats = {
                "seq": self.stats.get("seq", 0) + 1, "phase": "running", "opts": opts,
                "infer_ms": round(infer_ms, 1), "invalid_pct": invalid_pct, "depth_range_mm": rng,
                "grids": grids, "stability": stability, "ref": sorted(self.ref),
                "points": points, "has_color": color is not None,
                "last_snapshot": self.stats.get("last_snapshot", ""),
            }
        if "snapshot" in want:
            self._snapshot()

        with_ref = " · ".join(f"{LABEL[k]} {v}" for k, v in stability.items())
        self.state(phase="도는 중", model=opts["model"], infer_ms=round(infer_ms, 1),
                   invalid_pct=invalid_pct, depth_range=rng, stability=with_ref or "기준 없음")
        try:
            # 게이트웨이는 `/api/vision/preview/<이름>` 을 버스 `det_<이름>` 에서 읽는다
            self.publish_preview("det_defm_pca", preview)
        except Exception as e:
            self.log.debug("프리뷰 발행 실패: %s", e)

    def _snapshot(self):
        """지금 프레임의 패널·depth 를 런타임 폴더에 — 조명·모델별로 찍어 두고 나중에 나란히 본다."""
        with self.lock:
            panels, latest, stats = dict(self.panels), dict(self.latest), dict(self.stats)
        out = self.env.runtime_dir / "snapshots" / time.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        for name, data in panels.items():
            (out / f"{name}.jpg").write_bytes(data)
        cv2.imwrite(str(out / "depth_gray.png"), latest["gray"])
        np.save(out / "depth_m.npy", latest["meters"].astype(np.float16))
        (out / "info.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=str))
        self.log.info("스냅샷: %s", out)
        with self.lock:
            self.stats["last_snapshot"] = str(out)

    # ── 자기 화면 ──

    def _app(self):
        app = FastAPI()
        page = (HERE / "ui.html").read_text()
        plugin = self

        @app.get("/", response_class=HTMLResponse)
        async def index(request: Request):
            return page.replace("__PREFIX__", json.dumps(forwarded_prefix(request.scope)))

        @app.get("/img/{name}.jpg")
        async def img(name: str):
            with plugin.lock:
                data = plugin.panels.get(name)
            if not data:
                return Response(status_code=404)
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

        @app.get("/api/state")
        async def state():
            with plugin.lock:
                return JSONResponse({**plugin.stats, "models": MODELS, "taps": TAPS, "invalid_modes": INVALID_MODES,
                                     "depth_panels": DEPTH_PANELS, "color_panels": COLOR_PANELS})

        @app.post("/api/opts")
        async def opts(request: Request):
            body = await request.json()
            with plugin.lock:
                o = plugin.opts
                if body.get("model") in MODELS:
                    o["model"] = body["model"]
                if body.get("tap") in TAPS:
                    o["tap"] = body["tap"]
                if body.get("invalid") in INVALID_MODES:
                    o["invalid"] = body["invalid"]
                if "baseline" in body:
                    o["baseline"] = bool(body["baseline"])
                near = float(body.get("near_mm", o["near_mm"]))
                far = float(body.get("far_mm", o["far_mm"]))
                if 0 <= near < far:
                    o["near_mm"], o["far_mm"] = near, far
                return dict(o)

        @app.post("/api/click")
        async def click(request: Request):
            body = await request.json()
            space = body.get("space")
            if space not in plugin.points:
                return JSONResponse({"error": "space"}, status_code=400)
            with plugin.lock:
                if body.get("clear"):
                    plugin.points[space] = None
                else:
                    plugin.points[space] = (min(1.0, max(0.0, float(body["x"]))),
                                            min(1.0, max(0.0, float(body["y"]))))
                return dict(plugin.points)

        @app.post("/api/{action}")
        async def action(action: str):
            if action not in ("ref_set", "ref_clear", "snapshot"):
                return JSONResponse({"error": action}, status_code=404)
            with plugin.lock:
                plugin.want.add(action)
            return {"queued": action}

        return app


if __name__ == "__main__":
    raise SystemExit(DefmProbe.main())
