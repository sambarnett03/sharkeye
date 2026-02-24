import cv2
import av
import av.datasets


def stride_iterator(video_path, vid_stride):
    """
    Iterates with cv2 each vid_stride frame
    """
    vidcap = cv2.VideoCapture(video_path)
    frame_idx = 0

    while vidcap.isOpened():
        ret, frame = vidcap.read()
        if ret:
            if frame_idx % vid_stride == 0:
                time_ms = vidcap.get(cv2.CAP_PROP_POS_MSEC)
                yield frame, time_ms, frame_idx
            frame_idx += 1
        else:
            break


def keyframe_iterator(video_path):
    """
    Iterates quickier with pyav each keyframe
    """
    content = av.datasets.curated(video_path)
    with av.open(content) as container:
        video_stream = container.streams.video[0]  # take only video stream
        video_stream.codec_context.skip_frame = "NONKEY"  # and only keyframes (1fps)
        fps = float(video_stream.average_rate)
        for frame in container.decode(video_stream):
            time_ms = round((frame.pts * video_stream.time_base) * 1000)
            frame_idx = round(time_ms * fps / 1000)
            yield frame.to_image(), time_ms, frame_idx
