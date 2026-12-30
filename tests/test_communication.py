import unittest
from palmvector.communication import MessageGate


class MessageTests(unittest.TestCase):
    def setUp(self):
        self.g = MessageGate({"G01":"Hello", "G06":"Yes"})
        self.t = -100

    def frames(self,n,code="G01",reason="ok",side="Right"):
        events = []
        for _ in range(n):
            self.t += 100
            event = self.g.update(self.t,side,code,reason)
            if event:
                events.append(event)
        return events

    def test_boundary(self):
        self.assertEqual(self.frames(8),[])
        self.assertEqual(self.frames(1),["G01"])

    def test_lock(self):
        self.assertEqual(self.frames(50),["G01"])
        self.assertEqual(self.frames(20,"G06"),[])

    def test_release(self):
        self.frames(10)
        self.frames(5,"Unavailable","missing","")
        self.assertEqual(self.frames(10,"G06"),["G06"])

    def test_dropout(self):
        self.frames(10)
        self.frames(4,"Unavailable","missing","")
        self.assertEqual(self.frames(10),[])

    def test_invalid_no_release(self):
        self.frames(10)
        self.frames(10,"Unavailable","invalid_geometry")
        self.frames(10,"Unknown","sideways")
        self.assertTrue(self.g.locked)

    def test_gap_breaks_hold(self):
        self.frames(8)
        self.t += 200
        self.assertEqual(self.frames(5),[])

    def test_hand_change(self):
        self.frames(8)
        self.assertEqual(self.frames(5,side="Left"),[])

    def test_raw_disagreement(self):
        self.frames(8)
        self.assertEqual(self.frames(1,"G06"),[])
        self.assertEqual(self.frames(3),[])

    def test_gap_cannot_unlock(self):
        self.frames(10)
        self.frames(3,"Unavailable","missing","")
        self.t += 400
        self.frames(2,"Unavailable","missing","")
        self.assertTrue(self.g.locked)
