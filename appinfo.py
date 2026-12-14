"""Name, version, and the one kind of problem the app may show to a person."""
from __future__ import annotations

APP_NAME = "PetMaker"
VERSION = "1.0.0"
PUBLISHER = "PetMaker"
APP_USER_MODEL_ID = "PetMaker.DesktopPets.1"


class FriendlyError(Exception):
    """A problem we can explain to someone with no technical background.

    `message` is shown as-is: short, warm, no jargon. `detail` is only logged.
    """

    def __init__(self, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def __str__(self) -> str:
        return self.message if not self.detail else f"{self.message} ({self.detail})"
