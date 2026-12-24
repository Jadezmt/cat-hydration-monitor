# Cat Hydration Monitor

[![tests](https://github.com/Jadezmt/cat-hydration-monitor/actions/workflows/tests.yml/badge.svg)](https://github.com/Jadezmt/cat-hydration-monitor/actions/workflows/tests.yml)

A camera at the water bowl that tells me how much my cat Polo drinks (the site calls itself Polo Water). A Raspberry Pi records every visit to the bowl, a small vision-language model running on a PC at home decides whether the cat drank, and a website on the Pi shows today's drinking against a normal day, sends an email when something looks wrong, and prints a weekly report.

Everything runs on machines at home. No video is sent to a cloud service, no model was trained, and no hosted API is used.

![The home page while the cat drinks: a live banner appears, then the day's count goes from 0 to 1](docs/img/live-demo.gif)

*One visit to the bowl, played several times faster than it happened. A visit recorded by the Pi was replayed at its real speed on the development machine, against a copy of the Pi's database; the worker, the model and the website are the real ones. The banner appeared about 5 seconds after the first frame, and the page updated itself when the visit ended.*

## Why

A cat that drinks much more or much less than usual may be ill, and the change is easy to miss. I wanted numbers instead of an impression, without putting a camera feed from my home on someone else's server.

## How it works

```mermaid
flowchart LR
    cam[USB camera] --> capture
    subgraph pi[Raspberry Pi 4]
        capture[capture.py<br>motion events at 2 fps] --> files[(event folders)]
        files --> worker[worker<br>queue, sessions, alerts]
        worker <--> db[(SQLite)]
        web[FastAPI website] <--> db
    end
    worker -- frames, over the LAN --> ollama[Ollama on a PC with a GPU<br>qwen3.5:4b]
    second[second camera node<br>capture.py + uploader.py] -- POST /api/v1/events --> web
    web -- pages and live updates --> browser[phone or laptop]
    worker -- SMTP --> mail[email alerts]
```

1. **Capture.** `pi/capture.py` watches the camera at 2 frames a second, with the frame stream kept in RAM. When the picture differs from the empty scene it saves the frames as one *event*, and closes the event when the scene is quiet again.
2. **Judge.** The worker sends frames of each event to Ollama and asks for one label per frame: `drinking`, `sniffing`, `other` or `no_cat`. An event counts as drinking if any frame does. Events wait in a queue, so nothing is lost while the PC is rebooting or the network is down.
3. **Sessions.** Drinking events less than 60 seconds apart are merged into one drink, with a start, an end and a length.
4. **Website.** Pages read from SQLite. A person can confirm or correct each verdict, and those corrections are both what the statistics use and the ground truth for comparing models.

## What it does

| | |
|---|---|
| **Home page** | Drinks today against a normal day at this hour, a timeline of the day, and the latest drinks with a picture of each. |
| **Live status** | While something is at the bowl the worker labels the newest frame, and every open page shows a banner within a few seconds (Server-Sent Events). |
| **Alerts** | Low intake, a long gap without a drink, a silent camera, or a model that has stopped answering. Each is raised once and sent by email, with quiet hours at night; a model outage that lasts is reported again once a day. |
| **Weekly report** | A printable page for each week, with a summary mailed on Monday morning. |
| **Analytics** | Drinks per day, time of day, length of a drink, visits that ended without drinking, and how often the model was right. |
| **Labelling** | Verdicts can be confirmed or corrected next to the model's answer, or labelled blind on a page that never shows it. |
| **Model trial** | A candidate model or prompt judges the same events in the background and is compared with the one in use before it is promoted. |
| **Several cameras** | Another Pi can upload its events with a device token. Uploads are idempotent, so a retry after a dropped connection stores nothing twice. |
| **Several cats** | With more than one cat, a separate model call says which cat an event shows, and every statistic can be split by cat. |
| **Accounts** | Sign-in with scrypt password hashes, server-side sessions, CSRF tokens and a lockout after repeated failures. |

![Home page with the live banner and two alerts](docs/img/home.png)

*The home page with two alerts raised. This picture was rendered on the development machine from a copy of the Pi's database, which is why the camera shows as quiet.*

![Analytics page](docs/img/analytics.png)

![Weekly report](docs/img/weekly-report.png)

## Results

Two models and four prompts were compared on events from my own home, labelled by me: 423 events over eight days, 30 of them drinking. The prompt and model were chosen on the first 296 events (7 to 12 December 2026) and then checked on 127 later ones (13 and 14 December).

Drinking against everything else, with the chosen prompt `frame-short-v1`:

| Model | Drinks found | False alarms | Median time per event |
|---|---|---|---|
| `qwen3.5:4b` (in production) | 28 of 30 (recall 0.93, 95% interval 0.79 to 0.98) | 0 of 393 | 4.6 s |
| `qwen3.5:2b` | 29 of 30 | 4 of 393 | 3.4 s |

What the comparison showed:

- **A shorter prompt was better.** A longer prompt that described the scene and listed visual cues for each label raised nine false alarms on the first 296 events where the short one raised none.
- **One call per frame beat one call per clip.** Giving the model all frames of an event at once produced between 5 and 42 false alarms, depending on the model and prompt.
- **Thinking did not help.** Letting the model reason before answering made each event 13 to 22 times slower and found no more drinks.
- **The two misses have known causes.** In one, none of the frames sent to the model showed the cat. In the other the cat drank with its back to the camera.

Read these numbers with their limits in mind:

- There are only 30 drinking events, so the intervals are wide.
- The labels were made while looking at the production model's verdict, which favours that model. A blind labelling mode exists but had too few labels to use.
- It is one cat, one bowl and one camera position.
- The length of a drink is an estimate from frame times and has not been checked against a stopwatch.

The full output of the comparison is in [`reports/`](reports/), and the harness that produced it is in [`polo/eval/`](polo/eval/).

Other measurements, all on the development machine with the real model:

- The live banner showed a label a median of 4.3 seconds after an event began.
- A trial of `qwen3.5:2b` on 139 real events finished in 22 minutes with no failed calls.
- With two cats described in words, the identity step picked the right one in 34 to 36 of 36 trials on test pictures. I have one cat, so this has not been measured in a real two-cat home.

## Design notes

- **The Pi runs from an SD card with a limited write life.** The frame stream stays in `/dev/shm` and only frames that belong to an event reach the card. Nothing writes to the database once per loop or per request, logs rotate with small caps, and old frames are pruned by a retention policy.
- **The database schema is the contract.** `polo/db.py` holds the schema and its migrations; every other part reads and writes through it. A view, `event_effective`, resolves a person's label against the model's verdict in one place.
- **A broken feature cannot stop judging.** The worker calls alerts, live status, the model trial and reports through a hook that logs a failure and carries on.
- **The validated prompt is not touched by new features.** Cat identity is a separate second call, so the drinking results above still hold with several cats.
- **Every call to Ollama sets the context size.** Without it the server loads these models with a 262,144-token context, which fills the GPU and evicts the other model.

## Layout

| Path | What it is |
|---|---|
| `pi/capture.py` | Motion capture on the Pi. Standard library, Pillow and GStreamer only. |
| `pi/uploader.py` | Sends a second camera's events to the hub. Standard library only. |
| `pi/release.py` | Switches the Pi to a new release and rolls back one that is not healthy. Standard library only. |
| `polo/` | The app: schema, judging pipeline, worker, alerts, reports and the website (`polo/web/`). |
| `polo/eval/` | The model comparison harness. Runs on the development machine against a copy of the data. |
| `scripts/` | Deploying to the Pi, pulling data for development, and a simulated second camera. |
| `tests/` | 586 tests. They need no camera, no Pi and no model. |
| `reports/` | Output of the model comparison. |
| `legacy/` | The 2023 version. Kept for reference; nothing above uses it. |

## Running it

With Docker, one command starts the site on three weeks of made-up data:

```
docker compose up --build
```

Then open `http://localhost:8000` and sign in as `demo` with `demo-password`.

Without Docker, the website runs anywhere with Python 3.12 or newer:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
POLO_DATA_DIR=/tmp/polo-dev .venv/bin/python -m polo.seed --admin demo:demo-password
POLO_DATA_DIR=/tmp/polo-dev .venv/bin/uvicorn polo.web.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Then open `http://127.0.0.1:8000` and sign in with the same account.

Run the tests:

```
.venv/bin/python -m pytest
```

The real system needs three things:

1. A Raspberry Pi with a USB camera, running `pi/capture.py`, `python -m polo.worker` and the website. The header of `scripts/deploy_pi.sh` lists the cron entries that keep them alive.
2. A machine with Ollama and a vision model, reachable from the Pi. Set `POLO_OLLAMA_URL` if it is not at the address in `polo/config.py`.
3. For email alerts, an SMTP account entered on the website's alert settings page.

## Deploying to the Pi

`scripts/deploy_pi.sh` runs the tests, copies the new code beside the running code, and hands over to `pi/release.py` on the Pi, which:

1. stops the worker and the website and takes the lock files cron uses, so cron cannot start anything halfway through;
2. copies the database while nothing is writing to it;
3. swaps the code and runs the migrations as a step of their own;
4. starts both processes and asks `/healthz` whether the site is up, on this release, with the schema the code expects;
5. if any of that fails, swaps the old code back, restores the database copy if the schema had been changed, and checks that the old release answers.

Unchanged files are hard links to the live ones, so a deploy writes only what changed to the SD card. `scripts/deploy_pi.sh --rollback` returns to the previous release by hand, and `--status` shows what is live.

The manual rollback was tried on the running Pi on 20 December 2026: one `--rollback` to the release before, then a second one to come back. Each took the site and the worker down for about 1 second, both came back up each time, and the database held the same 792 events, 49 drinks and 435 labels before and after. Step 5, the automatic swap back from a release that fails its health check, is covered by the tests only; it has not yet happened on the Pi.

## Reaching it from outside the house

At home the site is plain HTTP on the LAN. To open it from anywhere without opening a port on the router, the Pi can join a [Tailscale](https://tailscale.com) network, and `tailscale serve` puts the site behind HTTPS for the devices in that network only:

```
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
sudo tailscale set --operator=$USER
tailscale serve --bg 8000
```

MagicDNS and HTTPS certificates have to be switched on first, on the DNS page of the Tailscale admin console. The site is then at `https://<machine>.<tailnet>.ts.net` for every device signed in to the same network, and still at its LAN address at home. Pages travel encrypted between the Pi and those devices; nothing is published to the internet.

What the app does for this:

- **Cookies and HTTPS.** A request that arrived over HTTPS gets `Secure` cookies and a `Strict-Transport-Security` header. A request over the LAN gets neither, so both ways in keep working.
- **The right address for the sign-in lockout.** `tailscale serve` passes requests on from `127.0.0.1` with the device's own address in `X-Forwarded-For`. uvicorn believes that header only from `127.0.0.1`, so the lockout counts each device separately, and a device on the LAN cannot claim another address or claim HTTPS.
- **Links in emails.** The site's address is a setting on the alert settings page. Set it to the `ts.net` address and the links in alert emails open from outside too.

One thing to know before switching HTTPS on: the certificate's name, `<machine>.<tailnet>.ts.net`, is recorded in the public Certificate Transparency logs, as every web certificate is. The site itself stays unreachable from outside the Tailscale network.

## History

The first version, from 2023, fine-tuned an EfficientNet B4 on drink / not-drink photos and streamed video from the Pi to a cloud GPU over a socket. Its files are in [`legacy/`](legacy/) and are kept for reference only.

In December 2026 the project was rebuilt around a local vision-language model, which removed the training data, the cloud server and the video stream leaving the house. Everything described above is the rebuilt version.

## License

MIT. See `LICENSE`.

## Contact

mintongzhuang@gmail.com
