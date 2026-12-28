#!/usr/bin/env python3
"""find-words — 적은 말을 카메라 영상에서 찾아 검출로 올린다.

정해진 80종만 아는 검출기는 분류 통을 "배" 라고 부른다. 말로 찾는 모델(Grounding DINO tiny, 코드·가중치 Apache-2.0)은 적은 것을 찾는다.
느리므로(GPU 0.1~0.3초) 몇 초에 한 번만 돈다 — 무엇이 어디 있는지를 부르는 데 쓰고, 움직이는 것을 쫓는 데는 `detector` 를 쓴다.

- **입력**: shm 프레임(BGR). 카메라를 열지 않는다.
- **출력**: 검출 `words_<스트림>` + 자기소개(`cams` = 검출 이름 → 스트림) + 프리뷰 `det_words_<스트림>`.

    piper-plugin run plugins/find-words --camera cam1=<스트림> --config '{"device":"cpu"}'
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from words import clean, korean, pairs  # noqa: E402

from piper_plugin import Plugin  # noqa: E402
from piper_plugin.detections import payload  # noqa: E402

MODEL = "IDEA-Research/grounding-dino-tiny"
TEXT = 0.25             # 네모가 어느 말의 것인지 가르는 문턱


class Finder:
    """모델 하나 — BGR 프레임에서 말들을 찾는다."""

    def __init__(self, device: str):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch, self.device = torch, device
        if device.startswith("cuda"):
            torch.set_num_threads(2)                   # 그림을 줄이는 데 코어를 다 쓰지 않는다 — 옆에서 로봇이 돈다
        logging.getLogger("httpx").setLevel(logging.WARNING)
        make = lambda cls, **k: cls.from_pretrained(MODEL, **k)  # noqa: E731
        try:                                           # 받아 둔 것이 있으면 인터넷을 안 본다
            self.proc, net = (make(c, local_files_only=True) for c in (AutoProcessor, AutoModelForZeroShotObjectDetection))
        except OSError:
            self.proc, net = (make(c) for c in (AutoProcessor, AutoModelForZeroShotObjectDetection))
        self.net = net.to(device).eval()

    def __call__(self, bgr, words: dict[str, str], conf: float):
        h, w = bgr.shape[:2]
        x = self.proc(images=bgr[..., ::-1].copy(), text=[list(words)], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.net(**x)
        r = self.proc.post_process_grounded_object_detection(out, x.input_ids, threshold=conf, text_threshold=TEXT, target_sizes=[(h, w)])[0]
        return clean(r.get("text_labels", r["labels"]), r["scores"].tolist(), r["boxes"].tolist(), words, (h, w))


def drawn(bgr, got):
    """네모와 찾은 말 — 영어로 쓴다(cv2 는 한글을 못 그린다)."""
    import cv2

    img = bgr.copy()
    for word, s, b in got:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 200, 255), 2)
        cv2.putText(img, f"{word} {s:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 200, 255), 1, cv2.LINE_AA)
    return img


class FindWords(Plugin):
    def setup(self):
        self.words = pairs(self.config.get("words"))
        if not self.words:
            self.stop("찾을 말이 없습니다 — 설정에 `red box=빨간 통` 처럼 한 줄에 하나씩 적으십시오")
        if bad := korean(self.words):
            self.stop(f"찾을 말은 영어로 적습니다 — 보일 이름은 = 뒤에: {', '.join(bad)}")
        streams = list(dict.fromkeys(s for s in self.cameras.values() if s))
        if not streams:
            self.stop("볼 카메라를 고르십시오")
        self.cams = {f"words_{s}": s for s in streams}
        self.device, self.conf = str(self.config["device"]), float(self.config["conf"])
        self.every = float(self.config["every_s"])
        self.state(phase="모델을 올리는 중 (처음에는 약 690MB 를 받습니다)")
        self.find = self.model()
        self.names = list(self.words)
        self.meta = {"model": MODEL.rsplit("/", 1)[-1], "device": self.device, "conf": self.conf, "fps": round(1 / self.every, 2), "cams": self.cams,
                     "classes": len(self.words)}
        self.readers = {n: self.camera(s) for n, s in self.cams.items()}
        self.last: dict[str, dict] = {}
        self.count = dict.fromkeys(self.cams, 0)
        self.due = 0.0
        self.log.info("찾는 말: %s", ", ".join(f"{k}={v}" for k, v in self.words.items()))

    def model(self) -> Finder:
        if self.device.startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                self.stop("GPU 가 안 보입니다 — 게이트웨이를 다시 시작해 보십시오. 장치를 cpu 로 바꾸면 몇 초에 한 번 찾습니다")
        try:
            return Finder(self.device)
        except OSError as e:
            self.stop(f"모델을 못 받았습니다 — 인터넷 연결을 확인하십시오 ({str(e).splitlines()[0][:160]})")

    def loop(self):
        self.publish_meta(self.meta)                   # TTL 이 짧다 — 찾는 사이에도 살아 있다고 알린다
        if time.monotonic() >= self.due:
            self.due = time.monotonic() + self.every
            for name, cam in self.readers.items():
                got = cam.read_new(timeout_s=0.0)
                if got is not None:
                    self.look(name, *got)
        self.sleep(min(0.3, max(self.due - time.monotonic(), 0.02)))

    def look(self, name: str, frame, seq: int, wall_ns: int):
        t0 = time.monotonic()
        got = self.find(frame, self.words, self.conf)
        ms = (time.monotonic() - t0) * 1000
        self.count[name] += 1
        self.publish_detections(name, frame.shape[:2], payload=payload(
            name, seq, wall_ns, frame.shape[:2], dict(enumerate(self.words.values())), [b for _, _, b in got], [s for _, s, _ in got],
            [self.names.index(w) for w, _, _ in got], speed={"inference": ms}, det_seq=self.count[name], publisher=self.name, model=self.meta["model"]))
        if self.config.get("preview", True):
            self.publish_preview(f"det_{name}", drawn(frame, got))
        self.last[name] = {self.words[w] for w, _, _ in got}
        self.state(phase="찾는 중", ms=round(ms), found=" · ".join(sorted(set().union(*self.last.values()))) or "없음")


if __name__ == "__main__":
    raise SystemExit(FindWords.main())
