# wego-piper-web-plugin

Official plugins for [PIPER Studio](https://github.com/WeGo-Robotics/wego-piper-web),
the web interface for LeRobot-based PIPER robot arms.

Each top-level folder is one self-contained plugin. You install it from the **Plugins** page
in PIPER Studio. A plugin uses only the public plugin SDK (`piper_plugin`) and the permission
scopes it declares. It never modifies the platform source.

> **Status:** this repository is new. Plugins are being moved here from the
> [`plugins/`](https://github.com/WeGo-Robotics/wego-piper-web/tree/master/plugins) folder of
> wego-piper-web. The reference examples (`hello`, `ui-demo`, `detect-and-start`) and the plugins
> the platform calls by name (`detector`, `recycling`) stay in wego-piper-web.

## Plugins

| Plugin | What it does | Version |
|---|---|---|
| _none yet_ | | |

## Layout

```
<plugin-name>/
  plugin.yaml        name, version, config fields, camera/arm slots, permissions, resources
  main.py            entry point
  requirements.txt   optional, for `python: venv` plugins (never list the SDK itself)
  ui/                optional, the plugin's own page ("Open UI" in Studio)
```

- The folder name must match `name` in `plugin.yaml`.
- Set `requires: { piper: ">=0.5.xx" }` to the oldest PIPER Studio version the plugin works with.
  Studio refuses to install or start a plugin outside that range.

## Install on a robot

**From Studio:** go to **Plugins**, then use **Upload zip**.

Build the zip from this repository:

```bash
git archive --prefix=<plugin-name>/ -o <plugin-name>.zip HEAD:<plugin-name>
```

**From a terminal:**

```bash
ROBOT=http://<robot-address>   # no port for Docker installs (80); :8000 for source installs
curl -X POST "$ROBOT/api/plugins/install/zip?replace=true" --data-binary @<plugin-name>.zip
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

piper-plugin check --json <plugin-name>
piper-plugin run <plugin-name> --camera watch=<stream> --api http://<robot-address> --dry-run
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

One plugin per pull request. A pull request changes only that plugin's folder.
Bump `version` in `plugin.yaml` whenever the plugin changes.

## License

[Apache License 2.0](LICENSE), the same as wego-piper-web.
