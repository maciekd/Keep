import time
import numpy as np
from unittest.mock import patch


class TestTimestamp:

    @patch('sounddevice.play')
    @patch('soundfile.read')
    def test_playsound_end_updates_timestamp(self, mock_sf_read, mock_sd_play):
        mock_sf_read.side_effect = [
            (np.array([0.4, 0.5, 0.6]), 44100),
        ]

        from interfaces.voice.server_audio.PlaySound import PlaySound
        PlaySound.last_time_sound_played_on_server = 0

        ps = PlaySound()
        before = time.time()
        ps.playsound_end()
        after = time.time()

        assert before <= PlaySound.last_time_sound_played_on_server <= after
