# Plan of Action

## Objective

My main goal was to build a system which can count the objects, calculate individual object speed and also the conveyor belt speed using a fixed CCTV camera. I wanted to make it lightweight enough to run on edge devices without using any heavy AI models.

## Step 1: Creating a Real World Setup

First I tried to replicate an actual conveyor belt at my home using a yellow bedsheet and a rolling pin. I placed red tape at every 10 cm on the edge of the belt and used my phone as a fixed CCTV camera at an inclined angle with 720p resolution.

## Step 2: Creating Different Test Cases

Instead of testing everything on a single video, I recorded different videos for empty belt, normal object flow, touching objects, uneven gaps, belt stoppage and low light conditions. This helped me to understand where exactly my approach is failing.

## Step 3: Object Detection Without AI Model

I did not used any AI model for object detection. The code first learns the colour of the belt, and anything which is not matching the belt colour and surrounded by the belt is considered as an object.

I used hue instead of directly using RGB because it is comparatively less affected by lighting changes.

## Step 4: Handling Camera Perspective

Since the camera is placed at an angle, the objects near the camera looks bigger than the objects far away. I used the red tape markings for distance calibration and the straight belt stripe as a reference for perspective correction, so I can calculate distance in centimetres instead of pixels.

## Step 5: Calculating Belt Speed Independently

One thing I wanted to make sure is that the belt speed should not depend on the object speed. So I calculated it using the displacement of red tape markings between frames.

Even if there is no object on the belt, the system can still calculate its speed and show STOPPED when the belt stops.

## Step 6: Object Tracking and Counting

I assigned a unique ID to every detected object and used the belt speed to predict its position in the upcoming frames. An object is counted only when it crosses the counting line in the correct direction.

I also maintained the counting status of each ID so that same object does not get counted multiple times.

## Step 7: Handling Edge Cases

There were few cases where the normal detection and tracking approach was not enough.

- Separated touching objects using image processing.
- Prevented duplicate counting when the belt stops.
- Paused detection during low light and displayed a LOW LIGHT warning.
- Compared individual object speed with belt speed to identify possible slipping or jamming.

## Step 8: Testing and Improving

I tested each video separately and checked whether the correct objects are getting counted, rather than just comparing the final count.

Whenever I made any changes in the algorithm, I tested it again on other videos to make sure the previous working cases are not getting affected.

## Step 9: Results and Limitations

Out of 30 objects, the system successfully counted 26 objects with zero false positive counts, achieving a counting recall of 86.67%.

The remaining 4 objects were missed because of occlusion, where one object was completely or partially hiding another object from the camera.

There are few possible improvements for this:

- Placing the camera directly above the conveyor belt.
- Using guide rails to avoid overlapping of objects.
- Using a lightweight model like YOLO Nano if the hardware allows.

My priority throughout this project was to solve the problem using classical computer vision first, instead of directly jumping into deep learning. This keeps the system computationally lightweight and more suitable for edge devices.