# The view counter

The Cloudflare Worker behind `count.keep-ai.dev`: it counts the views of the repository's documents
the readme links to. Such a link stays a plain link, so the GitHub app opens it in the app; the
document ends in a 1×1 image from here, and each fetch of it is a `doc_view` event in PostHog with
the document's name as `doc` (`COUNTED_DOCUMENTS` in `docs/site.py`). Only the maintainer deploys it.

The count is approximate and holds nothing of the reader: GitHub fetches the image through its own
proxy, which may keep it for a while, and a view from anywhere counts, not only one from the readme.

## Deploy

Needs Node, and the `keep-ai.dev` zone in the Cloudflare account `wrangler` is logged in to.

```bash
cd tools/view_counter
npx wrangler login          # once per machine
npx wrangler deploy         # creates count.keep-ai.dev on the first run
```

## Try it

```bash
curl -s -o /dev/null -w '%{http_code} %{content_type}\n' https://count.keep-ai.dev/local-ai.gif
```

`200 image/gif`, and a `doc_view` in PostHog's Activity a moment later.
