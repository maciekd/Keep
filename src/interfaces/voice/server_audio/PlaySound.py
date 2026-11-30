import time

import sounddevice as sd
import soundfile as sf


class PlaySound:
    """Plays the server's short UI sound: the end-of-reply chime."""

    last_time_sound_played_on_server: float = time.time()

    _instance: 'PlaySound | None' = None

    @classmethod
    def get_instance(cls) -> 'PlaySound':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.end_sample, self.fs2 = sf.read('res/end.wav')
        self.end_sample *= 0.2
        PlaySound._instance = self

    def playsound_end(self):
        sd.play(self.end_sample, self.fs2, latency='low')
        PlaySound.last_time_sound_played_on_server = time.time()
