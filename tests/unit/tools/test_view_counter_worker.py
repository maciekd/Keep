"""The view counter (tools/view_counter/worker.js), run in node against a stand-in for PostHog: which
addresses are an image, what PostHog is told of a view, and that the image is still served when
PostHog is out of reach."""
import importlib.util
import json
import shutil
import subprocess
import tomllib

import pytest

from common.Paths import AISERVER_DIR

FOLDER = AISERVER_DIR / "tools" / "view_counter"

HARNESS = r"""
const spec = JSON.parse(process.env.COUNTER_SPEC);
const out = {};
for (const step of spec.steps) {
  const told = [];
  globalThis.fetch = async (url, init) => {
    if (step.unreachable) throw new Error("connect timeout");
    told.push({ url: String(url), body: JSON.parse(init.body) });
    return new Response("{}");
  };
  const pending = [];
  const response = await worker.fetch(new Request("https://count.example" + step.path, { method: step.method ?? "GET" }),
                                      spec.env, { waitUntil: (promise) => pending.push(promise) });
  await Promise.all(pending);
  out[step.name] = { status: response.status, type: response.headers.get("content-type"),
                     cache: response.headers.get("cache-control"),
                     bytes: [...new Uint8Array(await response.arrayBuffer())], told };
}
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def site():
    spec = importlib.util.spec_from_file_location("docs_site", AISERVER_DIR / "docs" / "site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def settings():
    return tomllib.loads((FOLDER / "wrangler.toml").read_text())


@pytest.fixture(scope="module")
def ran(site, settings):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    source = (FOLDER / "worker.js").read_text()
    assert "export default" in source, "the worker no longer exports its handler the way this test lifts it"
    steps = ([{"name": name, "path": f"/{name}.gif"} for name in site.COUNTED_DOCUMENTS]
             + [{"name": "unknown", "path": "/sails.gif"}, {"name": "the root", "path": "/"},
                {"name": "a path below", "path": "/docs/features.gif"},
                {"name": "a post", "path": "/features.gif", "method": "POST"},
                {"name": "unreachable", "path": "/features.gif", "unreachable": True}])
    run = subprocess.run([node, "--input-type=module", "-e", source.replace("export default", "const worker =", 1) + HARNESS],
                         capture_output=True, text=True, timeout=30,
                         env={"COUNTER_SPEC": json.dumps({"env": settings["vars"], "steps": steps}), "PATH": "/usr/bin:/bin"})
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.splitlines()[-1])     # above it: what the worker logged


def test_every_counted_document_is_an_uncached_gif_and_one_view_named_after_it(site, ran):
    for name in site.COUNTED_DOCUMENTS:
        step = ran[name]
        (told,) = step["told"]
        assert (step["status"], step["type"]) == (200, "image/gif")
        assert bytes(step["bytes"]).startswith(b"GIF89a")
        assert "no-store" in step["cache"]       # an image GitHub's proxy keeps is a view nobody counts
        assert told["body"]["event"] == "doc_view" and told["body"]["properties"]["doc"] == name


def test_a_view_makes_no_person_in_posthog(ran):
    bodies = [step["told"][0]["body"] for step in ran.values() if step["told"]]

    assert len({body["distinct_id"] for body in bodies}) == 1
    assert all(body["properties"]["$process_person_profile"] is False for body in bodies)


@pytest.mark.parametrize("name", ["unknown", "the root", "a path below", "a post"])
def test_anything_else_is_not_found_and_not_counted(ran, name):
    assert ran[name]["status"] == 404 and ran[name]["told"] == []


def test_the_image_is_served_while_posthog_is_out_of_reach(ran):
    assert ran["unreachable"]["status"] == 200 and ran["unreachable"]["told"] == []


def test_the_views_go_to_the_project_the_sites_visits_go_to(site, settings, ran):
    told = ran["features"]["told"][0]

    assert settings["vars"] == {"POSTHOG_HOST": site.POSTHOG_HOST, "POSTHOG_PROJECT_KEY": site.POSTHOG_PROJECT_KEY}
    assert told["url"].startswith(site.POSTHOG_HOST + "/") and told["body"]["api_key"] == site.POSTHOG_PROJECT_KEY


def test_the_counter_answers_at_the_address_the_documents_name(site, settings):
    (route,) = settings["routes"]

    assert site.COUNTER_URL == f"https://{route['pattern']}/"
