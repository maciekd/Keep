// Keep's view counter: the Cloudflare Worker behind count.keep-ai.dev. A document of the repository
// ends in an invisible image from here, and each fetch of it is one `doc_view` event in PostHog.
// GitHub runs no script on its pages and fetches every image through its own proxy, so nothing of
// the reader arrives: the count is all there is. Deploy: README.md.

const DOCUMENTS = ["features", "local-ai", "manual-install"];
const PIXEL = Uint8Array.from(atob("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"), (c) => c.charCodeAt(0));
// One id for every view, so PostHog makes no person of a fetch.
const READER = "github-reader";

async function count(document, env) {
  try {
    await fetch(env.POSTHOG_HOST + "/i/v0/e/", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ api_key: env.POSTHOG_PROJECT_KEY, event: "doc_view", distinct_id: READER,
                             properties: { doc: document, $process_person_profile: false } }),
    });
  } catch (error) {
    console.log(`doc_view ${document} not counted: ${error}`);
  }
}

export default {
  async fetch(request, env, ctx) {
    const document = new URL(request.url).pathname.match(/^\/([a-z-]+)\.gif$/)?.[1];
    if (request.method !== "GET" || !DOCUMENTS.includes(document)) return new Response("not found", { status: 404 });
    ctx.waitUntil(count(document, env));
    // no-store: GitHub's image proxy keeps what it may, and a kept image is a view nobody counts.
    return new Response(PIXEL, { headers: { "content-type": "image/gif", "cache-control": "no-store, max-age=0" } });
  },
};
