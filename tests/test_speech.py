import unittest
from unittest.mock import patch
from threading import Event
from palmvector.speech import Speaker


class SpeechTests(unittest.TestCase):
    def test_muted_events_stay_muted(self):
        s = Speaker()
        self.addCleanup(s.close)
        self.assertFalse(s.submit(1,"Hello"))
        s.toggle()
        self.assertFalse(s.submit(1,"Hello"))

    @patch("palmvector.speech.subprocess.Popen")
    def test_once_per_confirmation(self, spawn):
        s = Speaker(True)
        self.addCleanup(s.close)
        child = spawn.return_value
        child.communicate.return_value = (None,b"")
        child.returncode = 0
        self.assertTrue(s.submit(1,"Hello"))
        self.assertFalse(s.submit(1,"Hello"))
        self.assertTrue(s.submit(2,"Hello"))
        s.pool.submit(lambda: None).result(timeout=3)
        self.assertEqual(spawn.call_count,2)
        child.communicate.assert_called_with(b"Hello",timeout=15)

    @patch("palmvector.speech.subprocess.Popen")
    def test_mute_cancels_backlog(self, spawn):
        s = Speaker(True)
        self.addCleanup(s.close)
        ready,done = Event(),Event()
        child = spawn.return_value
        child.poll.return_value = None
        child.terminate.side_effect = done.set
        def play(*args,**kwargs):
            ready.set()
            done.wait(3)
            return None,b""
        child.communicate.side_effect = play
        s.submit(1,"Hello")
        self.assertTrue(ready.wait(2))
        s.submit(2,"Yes")
        s.toggle()
        s.pool.submit(lambda: None).result(timeout=4)
        self.assertEqual(spawn.call_count,1)
        child.terminate.assert_called_once()

    @patch("palmvector.speech.subprocess.Popen",side_effect=OSError("test"))
    @patch("builtins.print")
    def test_failure_visible(self, log, spawn):
        s = Speaker(True)
        self.addCleanup(s.close)
        s.submit(1,"Hello")
        s.pool.submit(lambda: None).result(timeout=3)
        self.assertTrue(s.failed)
