from unittest.mock import Mock, patch


class TestCmdSendImessage:
    def test_returns_send_result_synchronously(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            inst = Mock()
            inst.send.return_value = ""
            MockCls.get_instance.return_value = inst
            result = commands_instance.run("send_imessage", ["Charlotte", "On my way home"])
        assert result == ""
        inst.send.assert_called_once_with(
            "Charlotte", f"On my way home\n\n{commands_instance.AI_MESSAGE_SUFFIX}"
        )

    def test_the_footer_stays_home_when_the_setting_is_off(self, commands_instance):
        import common.ConfigManager as config_module
        real_get = config_module.config.get
        with patch.object(config_module.config, "get",
                          lambda key, *a, **k: False if key == "ai_message_footer" else real_get(key, *a, **k)), \
             patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            inst = Mock()
            inst.send.return_value = ""
            MockCls.get_instance.return_value = inst
            commands_instance.run("send_imessage", ["Charlotte", "On my way home"])
        inst.send.assert_called_once_with("Charlotte", "On my way home")

    def test_empty_recipient_returns_error_without_calling_send(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            result = commands_instance.run("send_imessage", ["", "just a body"])
            MockCls.get_instance.assert_not_called()
        assert "send_imessage failed" in result

    def test_empty_body_returns_error_without_calling_send(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            result = commands_instance.run("send_imessage", ["Alice", "  "])
            MockCls.get_instance.assert_not_called()
        assert "send_imessage failed" in result

    def test_literal_backslash_n_converted_to_newline(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            inst = Mock()
            inst.send.return_value = ""
            MockCls.get_instance.return_value = inst
            commands_instance.run("send_imessage", ["Bob", "line one\\nline two"])
        sent = inst.send.call_args[0][1]
        assert "line one\nline two" in sent
        assert "\\n" not in sent.split(commands_instance.AI_MESSAGE_SUFFIX)[0]

    def test_literal_crlf_and_tab_escapes_converted(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            inst = Mock()
            inst.send.return_value = ""
            MockCls.get_instance.return_value = inst
            commands_instance.run("send_imessage", ["Bob", "a\\r\\nb\\tc"])
        sent = inst.send.call_args[0][1]
        assert "a\nb\tc" in sent
        assert "\\r" not in sent and "\\t" not in sent

    def test_real_newlines_in_body_preserved(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as MockCls:
            inst = Mock()
            inst.send.return_value = ""
            MockCls.get_instance.return_value = inst
            commands_instance.run("send_imessage", ["Bob", "line one\nline two"])
        sent = inst.send.call_args[0][1]
        assert "line one\nline two" in sent


class TestSendImessageApproval:
    """The approval card names the handle the message goes to, or why there is none."""

    @staticmethod
    def _resolver(handle, err):
        return patch("integrations.imessage.IMessageIntegration.IMessageIntegration.resolve_recipient",
                     return_value=(handle, err))

    def test_describe_names_the_reason_when_the_recipient_does_not_resolve(self, commands_instance):
        with self._resolver(None, "unknown contact: Erik (cache has 3 names)"):
            text = commands_instance.describe("send_imessage", "Erik, hello")
        assert "Erik" in text and "unknown contact" in text
        assert "(" not in text.split("unknown contact")[0]   # no handle is promised

    def test_describe_shows_the_handle_the_message_goes_to(self, commands_instance):
        with self._resolver("+46701740605", None), \
             patch("integrations.imessage.IMessageIntegration.IMessageIntegration.display_name_for_handle",
                   return_value="Alice Smith"):
            text = commands_instance.describe("send_imessage", "Alice, hello")
        assert "+46701740605" in text and "Alice Smith" in text


class TestSendImessageCard:
    """`card_send_imessage`: the approval laid out as the message it is, addressed as the title is."""

    @staticmethod
    def _messages(handle="+46701740605", name="Charlotte Example", group=None, err=None):
        imessage = Mock()
        imessage.resolve_recipient.return_value = (None if err else handle, err)
        imessage.is_group_guid.return_value = group is not None
        imessage.group_for_handle.return_value = group
        imessage.display_name_for_handle.return_value = name
        return patch("integrations.imessage.IMessageIntegration.IMessageIntegration",
                     Mock(get_instance=Mock(return_value=imessage)))

    @staticmethod
    def _to(card):
        return dict(card.fields)["To"]

    def test_a_name_is_shown_with_the_number_it_resolved_to_as_in_the_title(self, commands_instance):
        params = ["Charlotte", "On my way home"]
        with self._messages():
            card = commands_instance.approval_card("send_imessage", params)
            title = commands_instance.describe("send_imessage", params)
        assert "Charlotte Example" in self._to(card) and "+46701740605" in self._to(card)
        assert title.endswith(self._to(card)), "the card and the title name the same addressee"

    def test_the_body_is_the_message_as_it_will_go(self, commands_instance):
        with self._messages():
            card = commands_instance.approval_card("send_imessage", ["Charlotte", "On my way\\nhome"])
        assert card.body.startswith("On my way\nhome")
        assert card.body.endswith(commands_instance.AI_MESSAGE_SUFFIX)

    def test_a_group_is_shown_as_the_group_and_its_members(self, commands_instance):
        family = Mock()
        family.describe.return_value = "Family (Charlotte, Frances)"
        with self._messages(handle="iMessage;+;chat4711", group=family):
            card = commands_instance.approval_card("send_imessage", ["Family", "Dinner at seven"])
        assert "group" in self._to(card) and "Family (Charlotte, Frances)" in self._to(card)
        assert "chat4711" not in self._to(card)

    def test_a_recipient_nobody_answers_to_says_why_on_the_card(self, commands_instance):
        with self._messages(err="unknown contact: Dave"):
            card = commands_instance.approval_card("send_imessage", ["Dave", "Hello"])
        assert "Dave" in self._to(card) and "unknown contact" in self._to(card)

    def test_a_number_written_out_is_shown_once(self, commands_instance):
        with self._messages(handle="+46701740605"):
            card = commands_instance.approval_card("send_imessage", ["+46701740605", "Hello"])
        assert self._to(card) == "+46701740605"

    def test_a_lookup_that_fails_still_shows_whom_the_model_named(self, commands_instance):
        with patch("integrations.imessage.IMessageIntegration.IMessageIntegration") as cls:
            cls.get_instance.side_effect = RuntimeError("no host")
            card = commands_instance.approval_card("send_imessage", ["Charlotte", "Hello"])
        assert self._to(card) == "Charlotte"

    def test_a_call_without_a_message_has_no_card(self, commands_instance):
        with self._messages():
            assert commands_instance.approval_card("send_imessage", ["Charlotte"]) is None
