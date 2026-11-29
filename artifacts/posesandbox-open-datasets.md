# poseSandbox: open pose and video datasets (context for Claude)

Written 2026-11-29. Covers a chat about which open datasets suit poseSandbox.

## What poseSandbox is

poseSandbox is Manu's webcam sandbox. It compares MediaPipe PoseLandmarker with MoveNet, has a Tk GUI with arm tracking, and records to CSV and mp4. The project docs have the full details (`posesandbox-context.md`, `claude/posesandbox-kinematic-model.md`, `claude/posesandbox_rom_anthropometry_references.md`).

## The question

Manu asked whether there are open datasets of videos to run pose extraction on, or datasets of poses themselves.

## The main point

The useful kind for poseSandbox is **video paired with mocap ground truth**. With that, MediaPipe and MoveNet can each be scored against real joint positions (MPJPE, joint-angle error, jitter) instead of only being compared with each other.

## Datasets checked by web search on 2026-11-29

| Dataset | What it has | Access / licence | Why it matters for poseSandbox |
|---|---|---|---|
| **Human3.6M** | Marker-based mocap with video: 3.6M frames from 4 cameras at 50 Hz, 15 activities, 7 annotated subjects | Registration required; non-commercial licence (terms not re-checked) | The standard 3D benchmark. http://vision.imar.ro/human3.6m |
| **AIST++** | Multi-view dance video with 3D keypoints and SMPL motion. 1,408 sequences, about 5.2 h, 10 genres | A script downloads the annotated videos from the AIST Dance DB; AIST terms of use apply | Keypoints are **COCO format**, so they map directly onto the 17 MoveNet joints. https://google.github.io/aistplusplus_dataset · https://github.com/google/aistplusplus_api |
| **HumanEva-I** | 3D ground-truth keypoints for 15 joints per frame, with the video frames | Original dataset needs registration; conversion uses MATLAB (via VideoPose3D) | A small, clean 3D benchmark. https://github.com/facebookresearch/VideoPose3D/blob/master/DATASETS.md |
| **UI-PRMD** | 10 physiotherapy exercises, each repeated 10 times by 10 healthy subjects. Recorded with **Vicon and Kinect** at the same time; positions and joint angles | ODC Public Domain (PDDL 1.0) | Closest match to the arm/ROM work. Skeleton data only, no RGB video. https://webpages.uidaho.edu/ui-prmd/ |
| **KIMORE** | Low-back-pain rehab exercises by patients and controls. RGB video, 2D and 3D skeletons (Kinect), clinical scores | See the paper (arXiv 2407.00521 discusses it) | The only single-view RGB rehab dataset, so MediaPipe and MoveNet can run on its video |
| **IntelliRehabDS (IRDS)** | Kinect rehab gestures, 29 subjects (15 patients) | CC BY 4.0 | Patient versus healthy movement. https://doi.org/10.3390/data6050046 |
| **PoseTrack** | In-the-wild multi-person video annotated with person tracks and 2D joints | Free | Tests temporal jitter and identity tracking. https://posetrack.net/ |

## From model memory, not checked in this chat

- **AMASS**: many mocap datasets unified into SMPL. Poses only, no video.
- **CMU Graphics Lab Motion Capture Database**: free mocap, with some video.
- **3DPW**: outdoor video with 3D poses derived from IMUs.
- **MPI-INF-3DHP** and **CMU Panoptic**: multi-view video with 3D ground truth.

Check the links and licences for these before using any of them.

## Recommendation and caveat

- Start with **AIST++** (COCO keypoints mean little joint remapping) and **UI-PRMD** (shoulder and elbow angles, relevant to the ROM work).
- **Caveat:** Kinect "ground truth" is itself a pose estimate. For any accuracy claim, use only the Vicon channel (UI-PRMD) or the marker mocap (Human3.6M, HumanEva).

## Open next steps (not decided)

- Which dataset to download first.
- A joint-mapping layer: MediaPipe's 33 landmarks and MoveNet's 17 COCO joints, mapped to each dataset's skeleton.
- Evaluation metrics: MPJPE (2D or 3D after alignment), joint-angle RMSE against Vicon, and temporal jitter.
