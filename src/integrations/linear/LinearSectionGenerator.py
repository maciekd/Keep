from assistant.prompt.PromptSectionGenerator import PromptSectionGenerator
from integrations.linear.LinearIntegration import LinearIntegration


class LinearSectionGenerator(PromptSectionGenerator):
    """Refreshes the Linear account, teams and states the linear toolkit carries, every hour."""
    key = "linear"

    UPDATE_INTERVAL = 60 * 60

    def __init__(self, prompt_manager):
        super().__init__(prompt_manager, "Linear")

    def _fetch_content(self) -> str:
        return LinearIntegration.get_instance().summary()
