# wego-piper-web-plugin

**English** | [한국어](README.ko.md)

Official plugins for [PIPER Studio](https://github.com/WeGo-Robotics/wego-piper-web),
the web interface for LeRobot-based PIPER robot arms.

Each plugin lives in its own folder under `plugins/`, which is that plugin's project root.
Release zips go in `release/`, and you install them from the **Plugins** page in PIPER Studio.
A plugin uses only the public plugin SDK (`piper_plugin`) and the permission scopes it declares.
It never modifies the platform source.

> **Status:** this repository is new. Plugins are being moved here from the
> [`plugins/`](https://github.com/WeGo-Robotics/wego-piper-web/tree/master/plugins) folder of
> wego-piper-web. The reference examples (`hello`, `ui-demo`, `detect-and-start`) and the plugins
> the platform calls by name (`detector`, `recycling`) stay in wego-piper-web.

## Plugins

| Plugin | What it does |
|---|---|
| [barcode](plugins/barcode/) | Reads barcodes and QR codes only inside a region you drag on the camera view and publishes them as detections. Codes outside the region are shown in gray and ignored. A ledger page lets you name each code. |
| [barcode-switch](plugins/barcode-switch/) | Switches the running policy to the right-arm policy that matches the QR number read by `barcode`, and back to the left-arm policy when the right arm returns. Holds the run if no QR was read. |
| [defm-probe](plugins/defm-probe/) | Feeds RealSense depth into DeFM, a depth-pretrained encoder, and shows feature PCA and click similarity side by side with ImageNet ResNet18 (depth grayscale and color). A sanity check before putting depth into a policy. |
| [episode-check](plugins/episode-check/) | Checks each episode right after it is recorded and shows a verdict (usable / trim / review / re-record) with the reason. |
| [find-words](plugins/find-words/) | Finds things in the camera image from plain words you type ("red box", "blue cube") and publishes them as detections. No training. Runs on this machine only. |
| [record-setup](plugins/record-setup/) | Compares the current follower arm pose with a saved start pose joint by joint, so each recording starts from the same pose. It never moves the arm. |

The latest version of each plugin is the highest-numbered zip in [`release/`](release/).

## Layout

```
plugins/
  <plugin-name>/         one plugin = one project root
    plugin.yaml          name, version, config fields, camera/arm slots, permissions, resources
    main.py              entry point
    requirements.txt     optional, for `python: venv` plugins (never list the SDK itself)
    ui/                  optional, the plugin's own page ("Open UI" in Studio)
    README.md            optional, notes for this plugin
    tests/               optional
release/
  <plugin-name>-<version>.zip
scripts/
  release.sh             builds a release zip
```

- The folder name must match `name` in `plugin.yaml`.
- Set `requires: { piper: ">=0.5.xx" }` to the oldest PIPER Studio version the plugin works with.
  Studio refuses to install or start a plugin outside that range.
- Every committed file in the plugin folder goes into the zip. To keep a folder out (for example
  `tests/`), add `tests/ export-ignore` to `plugins/<plugin-name>/.gitattributes`.

## Workflow

Each developer works on one branch per plugin, named `plugin/<plugin-name>`.

```bash
git switch master && git pull
git switch -c plugin/<plugin-name>      # first time; later: git switch plugin/<plugin-name> && git merge master
```

1. Develop in `plugins/<plugin-name>/` only.
2. Bump `version` in `plugin.yaml` and commit.
3. Build the release zip and commit it:

   ```bash
   scripts/release.sh <plugin-name>      # -> release/<plugin-name>-<version>.zip
   git add release/<plugin-name>-<version>.zip
   git commit -m "Release <plugin-name> <version>"
   ```

4. Open a pull request to `master` and merge it.

`scripts/release.sh` builds the zip from the committed tree, not the working folder. It refuses when:

- the plugin folder has uncommitted changes,
- the folder name and the `name` in `plugin.yaml` differ,
- a zip for that version already exists (bump the version),
- `piper-plugin check` fails (the check is skipped with a warning if `piper-plugin` is not installed).

Old zips stay in `release/` so you can roll a robot back to an earlier version.

## Install on a robot

**From Studio:** download the zip from `release/`, go to **Plugins**, then use **Upload zip**.

**From a terminal:**

```bash
ROBOT=http://<robot-address>   # no port for Docker installs (80); :8000 for source installs
ZIP=<plugin-name>-<version>.zip
curl -LO "https://github.com/WeGo-Robotics/wego-piper-web-plugin/raw/master/release/$ZIP"
curl -X POST "$ROBOT/api/plugins/install/zip?replace=true" --data-binary @"$ZIP"
```

If login is enabled on the robot, get a session cookie first with `POST /api/auth/login` and pass it with `-b`.

## Develop

Plugins run on the SDK **inside the robot's gateway**, so develop against the same version.
Check it under **Settings → Services** or at `GET /api/system/version` (`gateway.version`).

```bash
TAG=v0.5.28   # the robot's version
git clone --depth 1 --branch $TAG https://github.com/WeGo-Robotics/wego-piper-web.git ~/piper-src

python3 -m venv ~/.venvs/piper-plugin-dev && source ~/.venvs/piper-plugin-dev/bin/activate
pip install --no-compile ~/piper-src/bus ~/piper-src/shm ~/piper-src/plugin   # plugin-sdk after v0.5.28
pip install opencv-python-headless

piper-plugin check --json plugins/<plugin-name>
piper-plugin run plugins/<plugin-name> --camera watch=<stream> --api http://<robot-address> --dry-run
```

The full walkthrough is the
[plugin developer guide](https://github.com/WeGo-Robotics/wego-piper-web/blob/master/docs/plugin-developer-guide.md).
The contract (SDK table, rules, check order) is
[`plugins/README.md`](https://github.com/WeGo-Robotics/wego-piper-web/blob/master/plugins/README.md)
in wego-piper-web.

## Rules

- **Platform API first, plugin second.** If a plugin needs a call, permission scope, or screen slot
  that PIPER Studio does not have, open an issue in
  [wego-piper-web](https://github.com/WeGo-Robotics/wego-piper-web/issues). Describe what you are
  trying to do and what is missing. The platform API ships in its own PR first; the plugin is built
  on it afterwards. Do not patch the platform from a plugin.
- **Do not open devices.** Cameras, CAN, and RealSense belong to the host daemons. Read cameras
  through shared-memory segments only.
- **Do not move the arm directly.** Arms move only through inference (REST). Read arm state with `self.arm()`.
- **No blocking pop-ups in plugin pages.** `alert`, `confirm`, and `prompt` stall the E-stop heartbeat,
  and running inference or recording is killed after about 2 seconds. Use in-page modals.
- Use `self.sleep`, not `time.sleep`, so the plugin stops promptly on E-stop.
- On-screen text in `plugin.yaml` (`title`, `label`, `description`) is written in Korean.
  Studio translates it.

## Contributing

- One plugin per pull request. A pull request changes only `plugins/<plugin-name>/` and its zip in `release/`.
- Every merge to `master` that changes a plugin comes with a version bump and a new zip.
- Never replace or delete a published zip. Fix it with a new version.
- When you change the README, update both `README.md` (English) and `README.ko.md` (Korean).

## License

[Apache License 2.0](LICENSE), the same as wego-piper-web.
