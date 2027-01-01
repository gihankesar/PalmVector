import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from palmvector.ui.session import Session, save, validated


class SessionTests(unittest.TestCase):
    def test_events_survive_frame_replacement(self):
        def source(stop):
            for i,code in enumerate(["G01"]*20 + [None]*6 + ["G02"]*20):
                yield i*100,i,"Right" if code else "",code or "Unavailable","ok" if code else "missing"
        session = Session({"G01":"Hi","G02":"Stop"},source)
        session.run()
        self.assertEqual(len(session.frames),1)
        self.assertEqual(session.frames.pop()[0],45)
        self.assertEqual([session.events.get_nowait() for _ in range(3)],
                         [("message","G01"),("message","G02"),("end",None)])

    def test_stop(self):
        session = Session({},lambda stop: iter([(1,None,"","Unavailable","missing")]))
        session.stop.set()
        session.run()
        self.assertFalse(session.frames)
        self.assertEqual(session.events.get_nowait(),("end",None))

    def test_camera_error(self):
        def fail(stop):
            raise RuntimeError("Camera busy")
        session = Session({},fail)
        session.run()
        self.assertEqual(session.events.get_nowait(),("error","Camera busy"))
        self.assertEqual(session.events.get_nowait(),("end",None))

    def test_save(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"settings"/"phrases.json"
            defaults = {"G01":"Hello"}
            save({"G01":" Hi! "},defaults,path)
            with self.assertRaises(ValueError):
                save({"G01":" "},defaults,path)
            self.assertEqual(json.loads(path.read_text()),{"G01":"Hi!"})

    def test_invalid_mapping(self):
        for data in [{},{"G02":"Hallo"},{"G01":"a"*41},{"G01":42}]:
            with self.assertRaises(ValueError):
                validated(data,{"G01":"Hello"})
