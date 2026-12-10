"""The files of a Linear text: a shelf id uploaded on the way out, an issue's pictures shelved on the way in."""
from unittest.mock import patch

import pytest

from integrations.linear import LinearFiles, LinearModel
from integrations.linear.LinearClient import LinearError
from tests.unit.integrations.linear.linear_fakes import FakeLinear, FakeStorage, issue
from tests.unit.integrations.linear.test_linear_integration import WRITTEN, linear

PNG = b"\x89PNG\r\n\x1a\n" + b"a screenshot of the login loop"
PDF = b"%PDF-1.7 an invoice"
SIGNED = "https://storage.example/signed/abc?signature=s3cr3t"
ASSET = "https://uploads.linear.app/org-1/asset-1/shot"
STORED = "https://uploads.linear.app/org-1/asset-9/picture"


@pytest.fixture(autouse=True)
def _stop_patches():
    yield
    patch.stopall()


def upload_answer(asset=ASSET, headers=(("x-goog-content-length-range", "30,30"),), success=True):
    return {"fileUpload": {"success": success, "uploadFile": {
        "uploadUrl": SIGNED, "assetUrl": asset, "headers": [{"key": k, "value": v} for k, v in headers]}}}


def writing_api(**answers) -> FakeLinear:
    return FakeLinear(**{
        "FileUpload": upload_answer(), "CreateIssue": {"issueCreate": {"success": True, "issue": WRITTEN}},
        "Comment": {"commentCreate": {"success": True, "comment": {"url": "https://linear.example/ENG-7#c1"}}},
        **answers})


class TestOut:
    def test_a_picture_named_in_a_description_is_uploaded_and_its_address_stands_in_its_place(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png", "the mail PE-AB from alice@example.com")
        api, storage = writing_api(), FakeStorage()
        linear(api, default_team="ENG", storage=storage).create(
            "Login redirect loops", f"Seen on staging:\n\n![the loop]({shot.ref})\n\nEvery time.")
        assert api.sent("FileUpload") == [{"contentType": "image/png", "filename": "loop.png", "size": len(PNG)}]
        assert storage.puts == [(SIGNED, PNG, "image/png", {"x-goog-content-length-range": "30,30"})]
        assert api.sent("CreateIssue")[0]["input"]["description"] == f"Seen on staging:\n\n![the loop]({ASSET})\n\nEvery time."

    def test_the_upload_comes_before_the_write_it_is_part_of(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png")
        api = writing_api()
        linear(api, default_team="ENG").create("Login redirect loops", f"![]({shot.ref})")
        names = [name for name, _ in api.calls]
        assert names.index("FileUpload") < names.index("CreateIssue")

    def test_a_file_that_is_no_picture_is_linked_in_a_comment_whatever_was_written(self, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        api, storage = writing_api(), FakeStorage()
        linear(api, storage=storage).comment("ENG-7", f"The invoice: ![invoice]({invoice.ref}) and again [here]({invoice.ref}).")
        assert api.sent("Comment")[0]["input"]["body"] == f"The invoice: [invoice]({ASSET}) and again [here]({ASSET})."
        assert len(storage.puts) == 1 and storage.puts[0][1] == PDF

    def test_a_link_without_words_is_given_the_files_name(self, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        api = writing_api()
        linear(api).comment("ENG-7", f"[]({invoice.ref})")
        assert api.sent("Comment")[0]["input"]["body"] == f"[invoice.pdf]({ASSET})"

    def test_an_id_the_shelf_does_not_have_refuses_the_comment_before_anything_is_sent(self, shelf):
        api, storage = writing_api(), FakeStorage()
        with pytest.raises(LinearError, match="file#41"):
            linear(api, storage=storage).comment("ENG-7", "See ![shot](file#41)")
        assert not api.calls and not storage.puts

    def test_an_id_the_shelf_does_not_have_refuses_the_issue_before_anything_is_sent(self, shelf):
        api, storage = writing_api(), FakeStorage()
        with pytest.raises(LinearError, match="file#41"):
            linear(api, default_team="ENG", storage=storage).create("Login redirect loops", "[log](file#41)")
        assert not api.calls and not storage.puts

    def test_one_missing_file_among_several_uploads_none(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png")
        api, storage = writing_api(), FakeStorage()
        with pytest.raises(LinearError):
            linear(api, storage=storage).comment("ENG-7", f"![a]({shot.ref}) ![b](file#41)")
        assert not api.sent("FileUpload") and not storage.puts

    def test_a_refused_upload_writes_nothing_and_names_the_file(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png")
        api = writing_api()
        with pytest.raises(LinearError) as raised:
            linear(api, default_team="ENG", storage=FakeStorage(refuses=True)).create("Login redirect loops", f"![]({shot.ref})")
        assert "loop.png" in str(raised.value) and "403" in str(raised.value)
        assert not api.sent("CreateIssue")

    def test_linear_handing_out_no_address_writes_nothing_and_names_the_file(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png")
        api, storage = writing_api(FileUpload=upload_answer(success=False)), FakeStorage()
        with pytest.raises(LinearError, match="loop.png"):
            linear(api, storage=storage).comment("ENG-7", f"![]({shot.ref})")
        assert not storage.puts and not api.sent("Comment")

    def test_linears_own_refusal_of_a_file_reaches_the_llm_with_the_files_name(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png")
        api = writing_api(FileUpload=LinearError("Linear refused the request: File too large"))
        with pytest.raises(LinearError) as raised:
            linear(api).comment("ENG-7", f"![]({shot.ref})")
        assert "loop.png" in str(raised.value) and "File too large" in str(raised.value)

    def test_a_link_that_is_no_shelf_id_is_sent_as_written(self, shelf):
        api, storage = writing_api(), FakeStorage()
        text = "See [the anchor](page#3) and ![a picture](https://example.com/a.png) and file#2 in passing"
        linear(api, storage=storage).comment("ENG-7", text)
        assert api.sent("Comment")[0]["input"]["body"] == text
        assert not api.sent("FileUpload") and not storage.puts


    def test_a_link_to_something_else_keeps_its_place_beside_a_file_that_is_uploaded(self, shelf):
        """`[the anchor](page#3)` has the shape of an id and is none: it is not what gets the address."""
        shot = shelf.put(PNG, "loop.png", "image/png")
        api = writing_api()
        linear(api).comment("ENG-7", f"See [the anchor](page#3) and ![the loop]({shot.ref}) and [again](FILE#{shot.number})")
        assert api.sent("Comment")[0]["input"]["body"] == f"See [the anchor](page#3) and ![the loop]({ASSET}) and [again]({ASSET})"
        assert len(api.sent("FileUpload")) == 1, "one file named twice is uploaded once"

    def test_a_file_the_shelf_cannot_read_writes_nothing_and_names_the_file(self, shelf):
        shot = shelf.put(PNG, "loop.png", "image/png")
        api, storage = writing_api(), FakeStorage()
        with patch.object(type(shot), "data", side_effect=OSError(5, "Input/output error")), \
                pytest.raises(LinearError, match="loop.png"):
            linear(api, storage=storage).comment("ENG-7", f"![the loop]({shot.ref})")
        assert not api.calls and not storage.puts


def read(found: dict, assets: dict = None, storage: FakeStorage = None):
    storage = storage or FakeStorage({url: (data, "image/png") for url, data in (assets or {}).items()})
    return linear(FakeLinear(Issue={"issue": found}), storage=storage).issue(found["identifier"]), storage


def stored_issue(description: str = "", *comment_bodies: str) -> dict:
    comments = [{"body": body, "createdAt": f"2026-12-0{n + 1}T09:00:00.000Z", "user": {"name": "Alice Ek"}}
                for n, body in enumerate(comment_bodies)]
    return issue("ENG-12", "Login redirect loops", description=description,
                 comments={"nodes": comments, "pageInfo": {"hasNextPage": False}})


class TestIn:
    def test_a_picture_of_the_description_is_named_by_an_id_the_shelf_answers_with_its_bytes(self, shelf):
        text, storage = read(stored_issue(f"Seen on staging:\n![the loop]({STORED})"), {STORED: PNG})
        (ref,) = shelf.refs(text)
        assert f"![the loop]({ref})" in text and STORED not in text
        kept = shelf.get(ref)
        assert kept.data() == PNG and "ENG-12" in kept.origin and kept.mime_type == "image/png"

    def test_the_pictures_of_the_comments_are_shelved_too_and_one_address_is_fetched_once(self, shelf):
        other = STORED + "-2"
        text, storage = read(stored_issue(f"![a]({STORED})", f"Again: ![b]({STORED})", f"And ![c]({other})"),
                             {STORED: PNG, other: PNG + b"!"})
        assert storage.fetched == [STORED, other]
        first, second = shelf.refs(text)
        assert text.count(f"({first})") == 2 and f"![c]({second})" in text
        assert shelf.get(second).data() == PNG + b"!"

    def test_eight_pictures_are_fetched_and_the_rest_stay_links(self, shelf):
        urls = [f"{STORED}-{n}" for n in range(10)]
        text, storage = read(stored_issue("\n".join(f"![p{n}]({url})" for n, url in enumerate(urls))),
                             {url: PNG + bytes([n]) for n, url in enumerate(urls)})
        assert storage.fetched == urls[:LinearFiles.IMAGES_PER_READ]
        assert len(shelf.refs(text)) == LinearFiles.IMAGES_PER_READ
        assert all(url in text for url in urls[LinearFiles.IMAGES_PER_READ:])

    @pytest.mark.parametrize("foreign", [
        "https://example.com/tracker.png",
        "https://uploads.linear.app.evil.example/org/a.png",
        "https://uploads.linear.app@evil.example/org/a.png",
        "https://evil.example/uploads.linear.app/a.png",
        "https://uploads.linear.app:8443/org/a.png",
    ])
    def test_a_picture_outside_linears_storage_is_never_fetched_and_stays_a_link(self, shelf, foreign):
        # FakeStorage.asset fails the test for any address outside the storage.
        text, storage = read(stored_issue(f"![x]({foreign})", f"![y]({foreign})"))
        assert not storage.fetched and not shelf.refs(text) and text.count(foreign) == 2

    def test_a_picture_linear_does_not_hand_over_stays_a_link(self, shelf):
        text, storage = read(stored_issue(f"![gone]({STORED}) ![here]({STORED}-2)"), {STORED + "-2": PNG})
        assert f"![gone]({STORED})" in text
        assert len(shelf.refs(text)) == 1 and storage.fetched == [STORED, STORED + "-2"]

    def test_a_link_the_cap_would_have_cut_is_whole_because_it_is_rewritten_first(self, shelf):
        long_address = STORED + "/" + "a" * 200
        lead = "x" * (LinearModel.DESCRIPTION_LIMIT - 40)
        text, _ = read(stored_issue(f"{lead} ![the loop]({long_address})"), {long_address: PNG})
        (ref,) = shelf.refs(text)
        assert f"![the loop]({ref})" in text and "cut," not in text

    def test_a_picture_past_the_cap_is_not_fetched(self, shelf):
        lead = "x" * (LinearModel.DESCRIPTION_LIMIT + 5)
        text, storage = read(stored_issue(f"{lead} ![the loop]({STORED})"), {STORED: PNG})
        assert not storage.fetched and not shelf.refs(text)

    def test_what_a_read_names_can_be_put_on_the_next_issue(self, shelf):
        text, _ = read(stored_issue(f"![the loop]({STORED})"), {STORED: PNG})
        (ref,) = shelf.refs(text)
        api, storage = writing_api(), FakeStorage()
        linear(api, storage=storage).comment("OPS-3", f"Same as ENG-12: ![the loop]({ref})")
        assert storage.puts[0][1] == PNG and ASSET in api.sent("Comment")[0]["input"]["body"]

    def test_a_picture_captioned_with_a_file_name_is_shelved_under_it(self, shelf):
        """Linear's addresses are ids: the caption is the one place a name can come from, and
        it is the name the file goes out under when it is mailed or put on another issue."""
        text, _ = read(stored_issue(f"![login-loop.png]({STORED}) ![the loop on staging]({STORED}-2)"),
                       {STORED: PNG, STORED + "-2": PNG + b" again"})
        named, unnamed = (shelf.get(ref) for ref in shelf.refs(text))
        assert named.name == "login-loop.png"
        assert unnamed.name != "the loop on staging" and unnamed.kind == "image"

    def test_a_picture_the_shelf_does_not_take_stays_a_link(self, shelf):
        text, storage = read(stored_issue(f"![empty]({STORED})"), {STORED: b""})
        assert storage.fetched == [STORED]
        assert f"![empty]({STORED})" in text and not shelf.refs(text)
