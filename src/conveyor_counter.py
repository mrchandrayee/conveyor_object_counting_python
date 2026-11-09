import cv2
import numpy as np
import csv, time
from pathlib import Path
from datetime import datetime
from .tracker import CentroidTracker

class ConveyorCounter:
    def __init__(self,output_dir="output",save_video=True,config_path="config.json"):
        self.output_dir=Path(output_dir); self.output_dir.mkdir(parents=True,exist_ok=True)
        self.save_video=save_video
        self.config_path=Path(config_path)
        self.config=self._load_config()
        self.total_frames=0
        self.start_time=None
        self.writer=None
        self.csv_file=None
        self.csv_writer=None

    def _load_config(self):
        import json
        defaults={
            "roi":[[0.05,0.08],[0.95,0.08],[0.95,0.92],[0.05,0.92]],
            "count_line":0.50,
            "min_area":90,
            "max_area":12000,
            "yellow_hsv_lower":[12,65,65],
            "yellow_hsv_upper":[42,255,255],
            "orange_hsv_lower":[3,85,70],
            "orange_hsv_upper":[18,255,255],
            "blur_kernel":5,
            "max_track_distance":65,
            "max_missed_frames":10
        }
        if self.config_path.exists():
            try:
                with self.config_path.open(encoding="utf-8") as f:
                    loaded=json.load(f)
                defaults.update(loaded)
            except Exception as exc:
                print(f"[WARN] Could not read config: {exc}. Using defaults.")
        return defaults

    def _roi_points(self,w,h):
        return np.array([[int(x*w),int(y*h)] for x,y in self.config["roi"]],dtype=np.int32)

    def _detect(self,frame,roi_mask):
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        yl=np.array(self.config["yellow_hsv_lower"],dtype=np.uint8)
        yu=np.array(self.config["yellow_hsv_upper"],dtype=np.uint8)
        ol=np.array(self.config["orange_hsv_lower"],dtype=np.uint8)
        ou=np.array(self.config["orange_hsv_upper"],dtype=np.uint8)
        mask=cv2.bitwise_or(cv2.inRange(hsv,yl,yu),cv2.inRange(hsv,ol,ou))
        mask=cv2.bitwise_and(mask,roi_mask)
        k=max(3,int(self.config["blur_kernel"])|1)
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=2)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        detections=[]
        for contour in contours:
            area=cv2.contourArea(contour)
            if not self.config["min_area"]<=area<=self.config["max_area"]:
                continue
            x,y,w,h=cv2.boundingRect(contour)
            if h==0 or w==0: continue
            # Reject long conveyor edges and thin reflections.
            ratio=w/float(h)
            if ratio>5.0 or ratio<0.20: continue
            cx=x+w//2; cy=y+h//2
            detections.append((cx,cy,(x,y,w,h)))
        return detections,mask

    def _prepare_outputs(self,w,h,fps,source_name):
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_file=(self.output_dir/f"count_events_{stamp}.csv").open("w",newline="",encoding="utf-8")
        self.csv_writer=csv.writer(self.csv_file)
        self.csv_writer.writerow(["timestamp","event","track_id","total_count","center_x","center_y"])
        if self.save_video:
            path=self.output_dir/f"annotated_{stamp}.mp4"
            safe_fps=fps if fps and fps>0 else 25.0
            self.writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),safe_fps,(w,h))
            if not self.writer.isOpened():
                self.writer=None
                print("[WARN] Could not create annotated video.")

    def _draw(self,frame,points,line_y,detections,assignments,mask,fps):
        h,w=frame.shape[:2]
        overlay=frame.copy()
        cv2.polylines(overlay,[points],True,(0,220,255),2)
        cv2.addWeighted(overlay,0.85,frame,0.15,0,frame)
        cv2.line(frame,(0,line_y),(w,line_y),(255,80,30),2)
        cv2.putText(frame,"COUNT LINE",(12,max(22,line_y-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,130,60),1)
        for tr,det in assignments:
            x,y,bw,bh=det[2]
            color=(40,230,100) if tr.counted else (0,200,255)
            cv2.rectangle(frame,(x,y),(x+bw,y+bh),color,2)
            cv2.circle(frame,(tr.cx,tr.cy),3,(255,255,255),-1)
            cv2.putText(frame,f"ID {tr.track_id}",(x,max(16,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
        elapsed=max(time.time()-self.start_time,0.001)
        live_fps=self.total_frames/elapsed
        cv2.rectangle(frame,(8,8),(w-8,72),(10,20,32),-1)
        cv2.putText(frame,"CONVEYOR COUNT",(18,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,190,255),2)
        cv2.putText(frame,f"COUNT: {self.tracker.total_count}",(18,58),cv2.FONT_HERSHEY_SIMPLEX,.75,(80,255,100),2)
        cv2.putText(frame,f"Objects: {len(detections)}  FPS: {live_fps:.1f}",(max(15,w-190),58),cv2.FONT_HERSHEY_SIMPLEX,.42,(230,230,230),1)
        return frame

    def run(self,source=0):
        cap=cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._prepare_outputs(w,h,fps,str(source))
        self.start_time=time.time()
        self.tracker=CentroidTracker(
            max_distance=int(self.config["max_track_distance"]),
            max_missed=int(self.config["max_missed_frames"]),
            line_y=int(h*float(self.config["count_line"]))
        )
        points=self._roi_points(w,h)
        roi_mask=np.zeros((h,w),dtype=np.uint8)
        cv2.fillPoly(roi_mask,[points],255)
        print("Conveyor counter running. Press Q or ESC to quit.")
        last_count=0
        try:
            while True:
                ok,frame=cap.read()
                if not ok: break
                self.total_frames+=1
                detections,mask=self._detect(frame,roi_mask)
                line_y=int(h*float(self.config["count_line"]))
                self.tracker.line_y=line_y
                previous=self.tracker.total_count
                assignments=self.tracker.update(detections)
                if self.tracker.total_count>previous:
                    for tr,det in assignments:
                        if tr.just_counted:
                            self.csv_writer.writerow([datetime.now().isoformat(timespec="milliseconds"),"CROSSING",tr.track_id,self.tracker.total_count,tr.cx,tr.cy])
                annotated=self._draw(frame,points,line_y,detections,assignments,mask,fps)
                if self.writer: self.writer.write(annotated)
                cv2.imshow("Conveyor Count - Press Q to quit",annotated)
                key=cv2.waitKey(1)&0xFF
                if key in (ord("q"),27): break
        finally:
            cap.release()
            if self.writer: self.writer.release()
            if self.csv_file: self.csv_file.close()
            cv2.destroyAllWindows()
        print(f"Finished. Frames: {self.total_frames}; cumulative count: {self.tracker.total_count}")
        print(f"Output directory: {self.output_dir.resolve()}")
