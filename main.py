import argparse
from src.conveyor_counter import ConveyorCounter

def parse_source(value):
    try:
        return int(value)
    except ValueError:
        return value

def main():
    parser=argparse.ArgumentParser(description="Conveyor belt object counting")
    parser.add_argument("--source",default="0",help="Webcam index (0) or video file path")
    parser.add_argument("--output",default="output",help="Directory for CSV and annotated video")
    parser.add_argument("--no-save-video",action="store_true",help="Do not save annotated video")
    args=parser.parse_args()
    counter=ConveyorCounter(output_dir=args.output,save_video=not args.no_save_video)
    counter.run(parse_source(args.source))

if __name__=="__main__":
    main()
