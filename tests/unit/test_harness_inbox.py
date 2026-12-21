"""Exercise the tool arguments returned by a real harness batch."""

import base64
import json
from hashlib import sha256

import pytest

IMAGES = [
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGMQaPgHQQxwFgBXyAlV9mmW3QAAAABJRU5ErkJggg==",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("job", ["run_auto_memory", "run_auto_dream", "run_auto_project"])
async def test_harness_inbox_supplies_scoped_tool_arguments(make_app, tmp_path, job):
    source = tmp_path / "codex/2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [{"type": "session_meta", "payload": {"id": "abc", "cwd": "/work/mailer"}}]
    for turn_id, images in [("none", []), ("one", IMAGES[:1]), ("many", [*IMAGES, IMAGES[0]])]:
        user = dict(type="user_message", turn_id=turn_id, message=turn_id, images=images)
        done = dict(type="task_complete", turn_id=turn_id, last_agent_message="done")
        events.extend({"type": "event_msg", "payload": payload} for payload in (user, done))
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    config = {
        "connector": {"local_codex": {"start_at": "beginning"}},
        "context_agent": {"auto-project": {"projects": {"mailer": ["/work/mailer"]}}},
    }
    expected = [{"path": f"remefs://resource/images/{sha256(base64.b64decode(raw)).hexdigest()}.png"} for raw in IMAGES]
    async with make_app("default", components=config) as app:
        assert (await app.run_job("watch_codex")).success
        wrapper = app.context.components["agent_wrapper"]["default"]
        other = tmp_path / "workspace/resource/images/other.png"
        other.write_bytes(base64.b64decode(IMAGES[0]))

        async def reply(query, **kwargs):
            injected = kwargs["injected_job_kwargs"]
            agent = app.context.components["context_agent"][injected["_context_agent"]]
            note_image = agent.active.path.parent.child("note.png")
            (tmp_path / "workspace" / note_image.relative).write_bytes(other.read_bytes())
            assert not (await app.run_job("view_image", path=str(note_image), **injected)).success
            assert not (await app.run_job("view_image", **expected[0], **injected)).success
            inbox = await app.run_job("read_inbox", **injected)
            assert inbox.success, inbox.answer
            none, one, many = inbox.answer["items"]
            assert "reme_view_image" not in none
            assert one["reme_view_image"] == expected[:1]
            assert many["reme_view_image"] == expected
            for item in inbox.answer["items"]:
                assert set(item["reme_shell"]) == {"cmd"}
                assert "reme_shell.cmd" not in item and "reme_view_image.path" not in item
                text = await app.run_job("shell", **item["reme_shell"], **injected)
                assert text.success and item["turn_id"] in text.answer
                for image in item.get("reme_view_image", []):
                    preview = await app.run_job("view_image", **image, **injected)
                    assert preview.success and preview.answer["image_url"].startswith("data:image/png;base64,")
            invalid = await app.run_job("shell", **none["reme_shell"], expected_generation="manual", **injected)
            assert not invalid.success and "expected_generation" in invalid.answer
            assert invalid.metadata["file_system"]["error"]["code"] == "invalid_request"
            original = none["reme_shell"]["cmd"]
            none["reme_shell"]["cmd"] = "sed -n '1,6p' remefs://resource/codex/abc.jsonl"
            one["reme_view_image"][0]["path"] = "remefs://resource/images/other.png"
            assert not (await app.run_job("shell", **none["reme_shell"], **injected)).success
            assert not (await app.run_job("view_image", **one["reme_view_image"][0], **injected)).success
            reread = await app.run_job("read_inbox", **injected)
            assert reread.answer["items"][0]["reme_shell"] == {"cmd": original}
            assert reread.answer["items"][1]["reme_view_image"] == expected[:1]
            return {"status": "completed"}

        wrapper.reply = reply
        result = await app.run_job(job)
        assert result.success and result.answer["status"] == "completed", result.answer
