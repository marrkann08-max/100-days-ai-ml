"""Command-line interface: ``python -m kindred <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from bson import ObjectId

from kindred.config import OUTPUT, Settings
from kindred.domain import Consent, LifeStory, Mode, Person, Role, Scope

SCOPES = [s.value for s in Scope]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kindred", description="Digital-human conversation companion for dementia care.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    sub.add_parser("init-db", help="create collections, validators, indexes and retention rules")
    sub.add_parser("devices", help="list cameras, microphones and speakers")
    doc = sub.add_parser("doctor", help="check packages, MongoDB, devices and the language model before a session")
    doc.add_argument("--no-devices", action="store_true", help="skip the camera and audio checks")

    e = sub.add_parser("enroll", help="add a person with their life story and consent")
    e.add_argument("--name", required=True, help="pseudonym shown in reports, e.g. 'Resident B'")
    e.add_argument("--role", choices=[r.value for r in Role], default="resident")
    e.add_argument("--life-story", type=Path, help="JSON file with LifeStory fields")
    e.add_argument("--granted-by", default="self", help="'self' or the substitute decision-maker's relationship")
    e.add_argument("--scopes", nargs="*", default=[], choices=SCOPES, help="what the person consents to")

    w = sub.add_parser("withdraw", help="withdraw a person's consent (stops all further recording)")
    w.add_argument("person_id")

    a = sub.add_parser("build-avatar", help="build a digital-human rig and store it")
    a.add_argument("--photo", type=Path, help="photo of a consenting person (omit for the default face)")
    a.add_argument("--person", help="id of the person in the photo (needs the 'likeness' scope)")
    a.add_argument("--name", default="companion")
    a.add_argument("--preview", action="store_true", help="also save a contact sheet of expressions")

    r = sub.add_parser("run", help="start a live session")
    r.add_argument("--resident", required=True, help="resident id")
    r.add_argument("--avatar", help="avatar id (default: the built-in face)")
    r.add_argument("--mode", choices=[m.value for m in Mode], default="companion",
                   help="companion: the AI speaks; puppet: a live person drives the face from the camera")
    r.add_argument("--camera", type=int, default=0, help="camera index (see 'devices')")
    r.add_argument("--no-camera", action="store_true")
    r.add_argument("--mic", default=None, help="microphone index or name (default: system default)")
    r.add_argument("--no-mic", action="store_true", help="no microphone; combine with --type")
    r.add_argument("--type", action="store_true", help="type the resident's words instead of speaking")
    r.add_argument("--no-preview", action="store_true", help="no local window; render in a game engine only")
    r.add_argument("--no-voice", action="store_true", help="captions only, no synthesised speech")

    s = sub.add_parser("serve-avatar", help="stream an idle, blinking avatar to engine clients (engine development)")
    s.add_argument("--avatar", help="avatar id (default: the built-in face)")
    s.add_argument("--say", default="", help="optional line to lip-sync every few seconds")
    s.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = run until Ctrl+C)")

    d = sub.add_parser("demo", help="simulate weeks of sessions with synthetic data, then report")
    d.add_argument("--weeks", type=int, default=6)
    d.add_argument("--no-video", action="store_true")
    d.add_argument("--llm-notes", action="store_true", help="let the language model write the report's summary note")
    d.add_argument("--out", type=Path, default=OUTPUT)

    rep = sub.add_parser("report", help="write a caregiver report for a session")
    rep.add_argument("session_id")
    rep.add_argument("--out", type=Path, default=OUTPUT)
    rep.add_argument("--llm-notes", action="store_true")

    ss = sub.add_parser("sessions", help="list recent sessions with their length, turns and mood")
    ss.add_argument("--limit", type=int, default=15)
    ss.add_argument("--resident", help="only this resident's sessions (person id)")
    ss.add_argument("--real-only", action="store_true", help="leave out synthetic demo sessions")

    al = sub.add_parser("alerts", help="list open caregiver alerts")
    al.add_argument("--ack", help="acknowledge an alert by id")

    x = sub.add_parser("export", help="export a session's features as JSON for research (no transcripts by default)")
    x.add_argument("session_id")
    x.add_argument("--with-text", action="store_true", help="include transcripts (needs the transcripts scope)")
    x.add_argument("--out", type=Path)

    sub.add_parser("retention", help="delete media past its retention date")

    g = sub.add_parser("docs", help="regenerate docs/ from the code (data model, protocol, CLI)")
    g.add_argument("--api", action="store_true", help="also build the HTML API reference with pdoc")
    return p


def session_header() -> str:
    return f"{'id':<24}  {'started':<16}  {'resident':<14} {'mode':<9} {'length':>6} {'turns':>5} {'mood':>5} {'distress':>8}"


def session_row(session, name: str) -> str:
    """One line per session for the ``sessions`` command. Unfinished sessions show dashes."""
    s = session.summary
    flag = " (demo)" if session.synthetic else ""
    started = f"{session.started_at:%Y-%m-%d %H:%M}"
    if s is None:
        stats = f"{'-':>6} {'-':>5} {'-':>5} {'-':>8}"
    else:
        stats = (f"{s.duration_s / 60:>5.0f}m {s.resident_turns:>5} {s.mean_valence:>+5.2f} {s.distress_events:>8}")
    return f"{str(session.id):<24}  {started:<16}  {name[:14]:<14} {session.mode.value:<9} {stats}{flag}"


def _store(settings: Settings):
    from kindred.storage.store import MongoStore

    store = MongoStore(settings)
    if not store.ping():
        sys.exit(f"MongoDB is not reachable at {settings.mongo_uri}. Start it with: docker compose up -d")
    return store


def _rig_for(store, avatar_id: str | None):
    from kindred.avatar.rig import FaceRig

    if not avatar_id:
        return FaceRig.canonical(), None
    avatar = store.avatars.get(ObjectId(avatar_id))
    if avatar is None:
        sys.exit(f"no avatar {avatar_id}")
    rig = FaceRig.canonical() if avatar.source == "canonical" else _load_photo_rig(store, avatar)
    return rig, avatar


def _load_photo_rig(store, avatar):
    """Rebuild a photo rig from its stored source photo and landmarks (the GLB is the engine asset)."""
    import cv2
    import numpy as np

    from kindred.avatar.rig import FaceRig

    if avatar.photo_file_id is None or not avatar.landmarks:
        sys.exit(f"avatar {avatar.id} has no source photo stored")
    image = cv2.imdecode(np.frombuffer(store.media.get(avatar.photo_file_id), np.uint8), cv2.IMREAD_COLOR)
    return FaceRig.from_photo(image, np.array(avatar.landmarks), avatar.name)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()

    if args.command == "devices":
        from kindred.capture.devices import list_all

        for d in list_all():
            print(f"{d.kind:<11} {d.index:>3}  {d.name}  ({d.detail})")
        return 0

    if args.command == "doctor":
        from kindred import doctor

        text, code = doctor.report(doctor.run_all(settings, devices=not args.no_devices))
        print(text)
        return code

    if args.command == "docs":
        from kindred import docsgen

        for path in docsgen.write_all(api=args.api):
            print(f"wrote {path}")
        return 0

    if args.command == "demo":
        from kindred import demo

        _store(settings)
        result = demo.run(settings, weeks=args.weeks, video=not args.no_video, out_dir=args.out,
                          use_llm_notes=args.llm_notes)
        print(json.dumps(result, indent=2))
        return 0

    store = _store(settings)

    if args.command == "init-db":
        for line in store.init():
            print(line)
        return 0

    if args.command == "enroll":
        story = LifeStory.from_dict(json.loads(args.life_story.read_text(encoding="utf-8"))) if args.life_story else LifeStory()
        consent = Consent(granted_by=args.granted_by, scopes=[Scope(s) for s in args.scopes]) if args.scopes else None
        person = store.enroll(Person(role=Role(args.role), display_name=args.name, life_story=story), consent)
        print(person.id)
        return 0

    if args.command == "withdraw":
        print(f"withdrew {store.consents.withdraw(ObjectId(args.person_id))} consent record(s)")
        return 0

    if args.command == "build-avatar":
        return _build_avatar(store, args)

    if args.command == "run":
        from kindred.app import LiveSession

        resident = store.persons.get(ObjectId(args.resident))
        if resident is None:
            sys.exit(f"no person {args.resident}")
        rig, avatar = _rig_for(store, args.avatar)
        mic = int(args.mic) if args.mic and args.mic.isdigit() else args.mic
        LiveSession(settings, store, resident, rig, avatar, Mode(args.mode),
                    camera=None if args.no_camera else args.camera, microphone=mic,
                    use_mic=not args.no_mic, typed=args.type, preview=not args.no_preview,
                    voice=not args.no_voice).run()
        return 0

    if args.command == "serve-avatar":
        return _serve_avatar(store, settings, args)

    if args.command == "report":
        from kindred.reports import session_report

        print(session_report(store, ObjectId(args.session_id), args.out, use_llm=args.llm_notes))
        return 0

    if args.command == "sessions":
        query = {}
        if args.resident:
            query["resident_id"] = ObjectId(args.resident)
        if args.real_only:
            query["synthetic"] = False
        found = store.sessions.find(query, sort=[("started_at", -1)], limit=args.limit)
        names = {p.id: p.display_name for p in store.persons.find({"_id": {"$in": [x.resident_id for x in found]}})}
        print(session_header())
        for session in found:
            print(session_row(session, names.get(session.resident_id, "?")))
        return 0

    if args.command == "alerts":
        if args.ack:
            store.alerts.acknowledge(ObjectId(args.ack))
            print("acknowledged")
            return 0
        for a in store.alerts.open():
            print(f"{a.id}  {a.ts:%Y-%m-%d %H:%M}  {a.kind:<12} {a.message}")
        return 0

    if args.command == "export":
        return _export(store, args)

    if args.command == "retention":
        print(f"deleted {store.media.purge_expired()} expired media file(s)")
        return 0
    return 1


def _build_avatar(store, args) -> int:
    import cv2

    from kindred.avatar.gltf import export_glb
    from kindred.avatar.rig import FaceRig

    person = None
    if args.photo:
        from kindred.perception.face import FaceAnalyzer

        if not args.person:
            sys.exit("--person is required with --photo: whose face is this, and did they consent?")
        person = store.persons.get(ObjectId(args.person))
        if person is None or Scope.LIKENESS not in store.consents.scopes(person.id):
            sys.exit("that person has not granted the 'likeness' scope; enrol them with --scopes likeness")
        image = cv2.imread(str(args.photo))
        if image is None:
            sys.exit(f"cannot read {args.photo}")
        with FaceAnalyzer(video=False) as analyzer:
            obs = analyzer.analyze(image)
        if not obs.present:
            sys.exit("no face found in the photo; use a well-lit, front-facing picture")
        rig = FaceRig.from_photo(image, obs.landmarks, args.name)
    else:
        rig = FaceRig.canonical()
    glb = export_glb(rig)
    photo, landmarks = None, None
    if args.photo:
        photo = cv2.imencode(".jpg", image)[1].tobytes()
        landmarks = obs.landmarks[:468].tolist()
    avatar = store.save_avatar(args.name, glb, rig.blendshape_names, rig.source, person, photo, landmarks)
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{args.name}.glb"
    path.write_bytes(glb)
    print(f"avatar {avatar.id}  ({len(glb) / 1024:.0f} KB, {len(rig.blendshape_names)} morph targets) -> {path}")
    if args.preview:
        import numpy as np

        from kindred.avatar.render import render

        poses = [{}, {"jawOpen": 0.8}, {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8},
                 {"eyeBlinkLeft": 1, "eyeBlinkRight": 1}, {"browInnerUp": 1, "mouthFunnel": 0.6, "jawOpen": 0.2}]
        sheet = np.hstack([render(rig, w, size=(300, 340)) for w in poses])
        cv2.imwrite(str(OUTPUT / f"{args.name}-expressions.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return 0


def _serve_avatar(store, settings, args) -> int:
    from kindred.avatar.animator import Animator
    from kindred.avatar.gltf import export_glb
    from kindred.avatar.speech import TextOnlySpeaker
    from kindred.bridge.server import EngineBridge

    rig, _ = _rig_for(store, args.avatar)
    animator = Animator()
    bridge = EngineBridge(animator, rig.name, export_glb(rig), rig.blendshape_names,
                          settings.bridge_host, settings.bridge_port, settings.pose_rate_hz).start()
    print(f"Streaming '{rig.name}' on {bridge.url}. Open engine/godot in Godot and press Play.")
    speaker, start, next_line = TextOnlySpeaker(), time.monotonic(), 2.0
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            if args.say and time.monotonic() - start > next_line:
                animator.speak(speaker.say(args.say).track)
                bridge.caption("avatar", args.say)
                next_line += 8.0
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for r in bridge.ready_clients:
            print(f"engine connected: {r.engine} {r.version}, {r.morph_targets} morph targets")
        bridge.stop()
    return 0


def _export(store, args) -> int:
    session = store.sessions.get(ObjectId(args.session_id))
    if session is None:
        sys.exit(f"no session {args.session_id}")
    if args.with_text and not session.allows(Scope.TRANSCRIPTS):
        sys.exit("this session has no consent for transcripts")
    turns = []
    t0 = session.started_at
    for u in store.utterances.for_session(session.id):
        row = {"t": round((u.t_start - t0).total_seconds(), 2), "speaker": u.speaker.value,
               "duration_s": round(u.duration_s, 2), "voice": u.voice, "language": u.language,
               "affect": u.affect, "topic": u.topic}
        if args.with_text:
            row["text"] = u.text
        turns.append(row)
    # Pseudonymous: no person ids, names or absolute timestamps leave the database.
    data = {"session": {"mode": session.mode.value, "synthetic": session.synthetic, "backend": session.backend,
                        "weekday": t0.strftime("%A"), "summary": session.summary.__dict__ if session.summary else None},
            "turns": turns,
            "engagement": [{"t": round((e["_id"] - t0).total_seconds()), "presence": e["presence"],
                            "gaze": e["gaze"], "smile": round(e["smile"], 3)}
                           for e in store.faces.engagement(session.id)]}
    text = json.dumps(data, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
