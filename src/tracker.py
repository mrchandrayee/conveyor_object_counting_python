import math
from dataclasses import dataclass

@dataclass
class Track:
    track_id: int
    cx: int
    cy: int
    previous_side: int
    missed: int = 0
    counted: bool = False
    just_counted: bool = False

class CentroidTracker:
    """Small centroid tracker for conveyor objects; no external tracking model needed."""
    def __init__(self,max_distance=55,max_missed=8,line_y=0):
        self.max_distance=max_distance
        self.max_missed=max_missed
        self.line_y=line_y
        self.tracks={}
        self.next_id=1
        self.total_count=0

    def _side(self,y):
        return -1 if y < self.line_y else 1

    def update(self,detections):
        # detections are (cx, cy, bounding_box)
        unmatched=set(self.tracks)
        for existing in self.tracks.values():
            existing.just_counted=False
        assignments=[]
        for det in detections:
            cx,cy,_=det
            best_id=None; best_dist=self.max_distance
            for tid in list(unmatched):
                tr=self.tracks[tid]
                dist=math.hypot(cx-tr.cx,cy-tr.cy)
                if dist<best_dist:
                    best_dist=dist; best_id=tid
            if best_id is None:
                tr=Track(self.next_id,cx,cy,self._side(cy))
                self.tracks[self.next_id]=tr
                assignments.append((tr,det))
                self.next_id+=1
            else:
                tr=self.tracks[best_id]
                unmatched.remove(best_id)
                assignments.append((tr,det))

        for tr,det in assignments:
            cx,cy,_=det
            old_side=tr.previous_side
            new_side=self._side(cy)
            # Count once when the tracked centroid crosses the virtual line.
            if not tr.counted and old_side != new_side:
                self.total_count+=1
                tr.counted=True
                tr.just_counted=True
            tr.cx=cx; tr.cy=cy; tr.previous_side=new_side; tr.missed=0

        for tid in unmatched:
            self.tracks[tid].missed+=1
            if self.tracks[tid].missed>self.max_missed:
                del self.tracks[tid]
        return assignments
