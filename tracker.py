import supervision as sv

class PeopleTracker:
    def __init__(self):
        self.byte_tracker = sv.ByteTrack()

    def update(self, detections: sv.Detections):
        return self.byte_tracker.update_with_detections(detections)
