"""The photo library contract: the files behind the photos Keep has indexed, for the app's Photos tab.

The index itself (what is on a photo, its scores, the search) is the database's; what a library
adds is the bytes, by the index's photo id, and which photos are favorites as it stands now. The library is always an Integration too, and the one
that is on is found through `current()`, never by its folder's name. Every file is one on
disk: a player asks for a clip in many byte ranges, and none of them may read the whole of it."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from common.logging import trace
from common.Paths import CACHE_DIR

# What a library had to export, or fetch from its cloud, to have a file to hand out. It can be made
# again, so it is in no backup; `//wipe` deletes it with the state.
EXPORTS_DIR = CACHE_DIR / "photo_exports"


class PhotoLibrary(ABC):
    """What the integration that owns the photos implements. A file may take as long as a download
    does, and is None for a photo the library does not have (any more) or cannot get at."""

    @abstractmethod
    def favorites(self) -> set[str]:
        """The asset guids of what the user marked as a favorite. Asked for every list, so it is quick."""
        ...

    @abstractmethod
    def thumbnail(self, photo_id: int) -> Optional[Path]:
        """A small JPEG of a photo, or of a video's first picture."""
        ...

    @abstractmethod
    def picture(self, photo_id: int) -> Optional[Path]:
        """The JPEG a photo is looked at in."""
        ...

    @abstractmethod
    def video(self, photo_id: int) -> Optional[Path]:
        """A video's clip, as a phone can play it."""
        ...


def current() -> Optional[PhotoLibrary]:
    """The library that is on, resolved per call: a restarted integration is another instance."""
    from assistant.integration.IntegrationMonitor import IntegrationMonitor
    libraries = IntegrationMonitor.get_instance().of_type(PhotoLibrary)
    if not libraries:
        trace("Photo library: none is on")
        return None
    return libraries[0]
