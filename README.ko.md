# wego-piper-web-plugin

[English](README.md) | **한국어**

[PIPER Studio](https://github.com/WeGo-Robotics/wego-piper-web)(LeRobot 기반 PIPER 로봇 팔의 웹 인터페이스)의
공식 플러그인 모음이다.

플러그인마다 `plugins/` 아래 폴더 하나를 쓰고, 그 폴더가 그 플러그인의 프로젝트 루트다.
배포 zip 은 `release/` 에 두고, PIPER Studio 의 **플러그인** 페이지에서 설치한다.
플러그인은 공개 플러그인 SDK(`piper_plugin`)와 자기가 선언한 권한 범위만 쓴다.
플랫폼 소스는 고치지 않는다.

> **상태:** 새로 만든 저장소다. wego-piper-web 의
> [`plugins/`](https://github.com/WeGo-Robotics/wego-piper-web/tree/master/plugins) 폴더에서 플러그인을
> 옮겨 오는 중이다. 참고 예제(`hello`, `ui-demo`, `detect-and-start`)와 플랫폼이 이름으로 부르는
> 플러그인(`detector`, `recycling`)은 wego-piper-web 에 남는다.

## 플러그인

| 플러그인 | 하는 일 |
|---|---|
| [barcode](plugins/barcode/) | 카메라 화면에 드래그로 그린 인식 영역 안의 바코드·QR 만 읽어 검출로 올린다. 영역 밖 코드는 회색으로 보이고 무시한다. 장부 화면에서 번호마다 물품 이름을 붙인다 |
| [barcode-switch](plugins/barcode-switch/) | 바코드 읽기(barcode)가 읽은 QR 번호에 맞는 오른팔 정책으로 바꾸고, 오른팔이 돌아오면 왼팔 정책으로 되돌린다. QR 을 못 읽으면 추론을 유지(hold)한다 |
| [defm-probe](plugins/defm-probe/) | RealSense depth 를 깊이 전용 사전학습 인코더(DeFM)에 넣어 특징 PCA·클릭 유사도를 ImageNet ResNet18(depth 회색조·컬러)과 나란히 보여 준다. 정책에 depth 를 넣기 전 새니티 체크 |
| [episode-check](plugins/episode-check/) | 녹화 중 에피소드가 끝날 때마다 팔 움직임을 점검해 '사용 가능 / 트리밍 대상 / 검토 필요 / 재녹화 필요'와 이유를 보여 준다 |
| [find-words](plugins/find-words/) | 찾을 말("red box", "blue cube")을 적으면 카메라 영상에서 찾아 이름과 네모를 검출로 올린다. 학습이 필요 없고 이 기계 안에서만 돈다 |
| [record-setup](plugins/record-setup/) | 저장한 시작 자세와 지금 팔(팔로워) 자세를 관절별로 비교해, 녹화를 같은 자세에서 시작하게 돕는다. 팔은 움직이지 않는다 |

플러그인마다 최신 버전은 [`release/`](release/) 에서 번호가 가장 큰 zip 이다.

## 구조

```
plugins/
  <플러그인>/            플러그인 하나 = 프로젝트 루트 하나
    plugin.yaml          이름·버전·설정 항목·카메라/팔 슬롯·권한·자원
    main.py              진입점
    requirements.txt     선택. `python: venv` 플러그인용 (SDK 자체는 적지 않는다)
    ui/                  선택. 플러그인 자기 화면 (Studio 의 "UI 보기")
    README.md            선택. 이 플러그인의 설명
    tests/               선택
release/
  <플러그인>-<버전>.zip
scripts/
  release.sh             배포 zip 을 만든다
```

- 폴더 이름은 `plugin.yaml` 의 `name` 과 같아야 한다.
- `requires: { piper: ">=0.5.xx" }` 에 이 플러그인이 도는 가장 낮은 PIPER Studio 버전을 적는다.
  Studio 는 범위 밖이면 설치·시작을 거절한다.
- 플러그인 폴더에 커밋된 파일은 전부 zip 에 들어간다. 빼고 싶은 폴더(예: `tests/`)가 있으면
  `plugins/<플러그인>/.gitattributes` 에 `tests/ export-ignore` 를 적는다.

## 작업 흐름

개발자는 플러그인마다 브랜치 하나에서 일한다. 이름은 `plugin/<플러그인>` 이다.

```bash
git switch master && git pull
git switch -c plugin/<플러그인>      # 처음. 다음부터는: git switch plugin/<플러그인> && git merge master
```

1. `plugins/<플러그인>/` 안에서만 개발한다.
2. `plugin.yaml` 의 `version` 을 올리고 커밋한다.
3. 배포 zip 을 만들어 커밋한다.

   ```bash
   scripts/release.sh <플러그인>      # -> release/<플러그인>-<버전>.zip
   git add release/<플러그인>-<버전>.zip
   git commit -m "Release <플러그인> <버전>"
   ```

4. `master` 로 풀 리퀘스트를 열어 병합한다.

`scripts/release.sh` 는 작업 폴더가 아니라 **커밋된 내용**으로 zip 을 만든다. 다음 경우에는 거절한다.

- 플러그인 폴더에 커밋하지 않은 변경이 있다
- 폴더 이름과 `plugin.yaml` 의 `name` 이 다르다
- 그 버전의 zip 이 이미 있다 (버전을 올린다)
- `piper-plugin check` 가 실패한다 (`piper-plugin` 이 깔려 있지 않으면 경고만 하고 건너뛴다)

예전 zip 은 `release/` 에 그대로 남긴다. 로봇을 이전 버전으로 되돌릴 때 쓴다.

## 로봇에 설치

**Studio 에서:** `release/` 에서 zip 을 받고, **플러그인** 페이지의 **zip 업로드**로 올린다.

**터미널에서:**

```bash
ROBOT=http://<로봇 주소>   # 도커 설치는 포트 없이(80), 소스 설치는 :8000
ZIP=<플러그인>-<버전>.zip
curl -LO "https://github.com/WeGo-Robotics/wego-piper-web-plugin/raw/master/release/$ZIP"
curl -X POST "$ROBOT/api/plugins/install/zip?replace=true" --data-binary @"$ZIP"
```

로봇에 로그인이 켜져 있으면 먼저 `POST /api/auth/login` 으로 세션 쿠키를 받아 `-b` 로 넘긴다.

## 개발 환경

플러그인은 **로봇 게이트웨이 안의 SDK** 로 돈다. 그래서 같은 버전으로 개발한다.
버전은 **설정 → 서비스** 화면이나 `GET /api/system/version` 의 `gateway.version` 에서 본다.

```bash
TAG=v0.5.28   # 로봇의 버전
git clone --depth 1 --branch $TAG https://github.com/WeGo-Robotics/wego-piper-web.git ~/piper-src

python3 -m venv ~/.venvs/piper-plugin-dev && source ~/.venvs/piper-plugin-dev/bin/activate
pip install --no-compile ~/piper-src/bus ~/piper-src/shm ~/piper-src/plugin   # v0.5.28 다음부터는 plugin-sdk
pip install opencv-python-headless

piper-plugin check --json plugins/<플러그인>
piper-plugin run plugins/<플러그인> --camera watch=<스트림> --api http://<로봇 주소> --dry-run
```

처음부터 따라 하는 안내는 wego-piper-web 의
[플러그인 개발 안내서](https://github.com/WeGo-Robotics/wego-piper-web/blob/master/docs/plugin-developer-guide.md)다.
계약(SDK 표·규칙·검증 순서)의 정본은 wego-piper-web 의
[`plugins/README.md`](https://github.com/WeGo-Robotics/wego-piper-web/blob/master/plugins/README.md)다.

## 규칙

- **플랫폼 API 가 먼저, 플러그인은 그다음.** PIPER Studio 에 없는 호출·권한 범위·화면 자리가 필요하면
  [wego-piper-web](https://github.com/WeGo-Robotics/wego-piper-web/issues) 에 이슈로 요청한다. 무엇을
  하려는지, 무엇이 없어서 막히는지 적는다. 플랫폼 API 가 자기 PR 로 먼저 나가고, 플러그인은 그 뒤에
  그것을 써서 만든다. 플러그인 작업에서 플랫폼을 고치지 않는다.
- **장치를 열지 않는다.** 카메라·CAN·RealSense 는 호스트 데몬이 독점한다. 카메라는 공유 메모리
  세그먼트로만 읽는다.
- **팔을 직접 움직이지 않는다.** 팔은 추론(REST)으로만 움직인다. 상태는 `self.arm()` 으로 읽는다.
- **플러그인 화면에서 막는 팝업을 쓰지 않는다.** `alert`·`confirm`·`prompt` 는 E-stop heartbeat 를
  멈추게 하고, 약 2초 뒤 돌던 추론·녹화가 강제 종료된다. 화면 안의 모달을 쓴다.
- `time.sleep` 대신 `self.sleep` 을 쓴다. 그래야 E-stop 때 바로 멈춘다.
- `plugin.yaml` 의 화면 문구(`title`·`label`·`description`)는 한국어로 쓴다. Studio 가 번역한다.

## 기여

- 풀 리퀘스트 하나에 플러그인 하나. 고치는 곳은 `plugins/<플러그인>/` 과 `release/` 의 그 zip 뿐이다.
- 플러그인을 바꾸는 병합은 언제나 버전 올림과 새 zip 을 같이 가져온다.
- 이미 올린 zip 은 바꾸거나 지우지 않는다. 고칠 것은 새 버전으로 낸다.
- README 를 고치면 영어판(`README.md`)과 한국어판(`README.ko.md`)을 같이 고친다.

## 라이선스

[Apache License 2.0](LICENSE). wego-piper-web 과 같다.
