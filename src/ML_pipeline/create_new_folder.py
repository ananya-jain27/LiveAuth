import os
import errno
# import moviepy

#function to create new folder given a path 
def create_new_folder(path):
    try:
        #making a new folder
       os.makedirs(path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise


# from moviepy.video.io.VideoFileClip import VideoFileClip
# video = VideoFileClip("input/video/vide2.mp4")
# num_clips = 10
# interval = 5 * 50
# clip_duration = 50

# for i in range(num_clips):

#     start_time = i * interval
#     end_time = start_time + clip_duration

#     clip = video.subclipped(start_time, end_time)

#     output_name = f"clip_{i+1}.mp4"
#     clip.write_videofile(output_name)

# print("All clips generated successfully")