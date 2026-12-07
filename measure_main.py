"""Measure the time per step of the main loop in main.py.

Runs the same loop as main.py (same settings, same lab modules) for a fixed
number of frames and times each step with time.perf_counter():

    1. video capturing          cap.read()
    2. audio capturing          create the audio source, wait for 5 blocks
    3. audio signal processing  AGC + SRP for every block
    4. overlay and display      heatmap, blending, text, imshow, waitKey

The first frames are skipped (warm-up: camera start, delay table in
Geometry.py). Prints a summary table plus LaTeX rows for the exposé and
saves the time of every frame to loop_times.csv.

Usage:  python measure_main.py [number_of_frames]
"""
import csv
import sys
import time

import acoular as ac
import cv2
import numpy as np

import main  # reuse settings and device discovery of main.py
import AutomaticGainControl
import SRP
import Constants

NUM_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 100
WARMUP_FRAMES = 3
BLOCKS_PER_FRAME = 5  # same as BLOCK_SIZE * 5 in main.py
STEPS = ["Video capturing", "Audio capturing",
         "Audio signal processing", "Overlay and display"]


def run_one_frame(cap, agc):
    """Run one iteration of the main.py loop and return the time of each step in s."""
    t0 = time.perf_counter()
    ret, frame = cap.read()                                   # 1. video
    if not ret:
        raise RuntimeError("Camera read failed")
    t1 = time.perf_counter()

    audio_source = ac.SoundDeviceSamplesGenerator(             # 2. audio
        device=main.UMA16_DEVICE_INDEX,
        num_channels=main.NUM_CHANNELS,
        sample_freq=Constants.SAMPLE_RATE,
        num_samples=main.BLOCK_SIZE * BLOCKS_PER_FRAME,
    )
    output = 0.0
    t_processing = 0.0
    for block in audio_source.result(main.BLOCK_SIZE):
        tp = time.perf_counter()                               # 3. processing
        tmp = agc.process(block)
        output += SRP.EvalSteeringResponsePower(tmp, SamplingRate=Constants.SAMPLE_RATE)
        t_processing += time.perf_counter() - tp
    t2 = time.perf_counter()

    with np.errstate(invalid='ignore'):  # SRP values can be negative -> NaN, as in main.py
        heatmap = 10 * np.log10(output + 1e-12)                # 4. overlay
        heatmap = np.flipud(np.fliplr(heatmap))
        max_db, min_db = np.nanmax(heatmap), np.nanmin(heatmap)
        heatmap_norm = np.nan_to_num((heatmap - min_db) / (max_db - min_db) * 255).astype(np.uint8)
    heatmap_resized = cv2.resize(heatmap_norm, (frame.shape[1], frame.shape[0]),
                                 interpolation=cv2.INTER_CUBIC)
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(frame, 1 - main.BLEND_ALPHA, heatmap_color, main.BLEND_ALPHA, 0)
    cv2.putText(blended, "Measuring loop times", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow('Simple Live Acoustic Camera (UMA-16)', blended)
    cv2.waitKey(1)
    t3 = time.perf_counter()

    return (t1 - t0, (t2 - t1) - t_processing, t_processing, t3 - t2)


def print_results(times):
    """Print mean time per step, share and FPS, plus LaTeX rows for the exposé."""
    mean_ms = times.mean(axis=0) * 1000
    total_ms = mean_ms.sum()
    std_total_ms = times.sum(axis=1).std() * 1000
    fps = 1000 / total_ms

    print(f"\nMean over {len(times)} frames (after {WARMUP_FRAMES} warm-up frames):\n")
    print(f"{'Step':<26}{'Time per frame':>16}{'Share':>9}")
    for name, ms in zip(STEPS, mean_ms):
        print(f"{name:<26}{ms:>13.1f} ms{ms / total_ms * 100:>8.1f}%")
    print(f"{'Total':<26}{total_ms:>13.1f} ms   (std {std_total_ms:.1f} ms)")
    print(f"Frame rate: {fps:.2f} fps\n")

    print("LaTeX rows for Table 2 of the exposé:\n")
    for name, ms in zip(STEPS, mean_ms):
        print(f"    {name:<24} & {ms:.1f}\\,ms & {ms / total_ms * 100:.1f}\\,\\% \\\\")
    print("    \\midrule")
    print(f"    Total ($\\approx$\\,{fps:.1f}\\,fps) & {total_ms:.1f}\\,ms & 100\\,\\% \\\\")


def main_measurement():
    if not main.find_uma16_device() or not main.find_camera():
        return
    cap = cv2.VideoCapture(main.CAMERA_INDEX)
    agc = AutomaticGainControl.AutomaticGainControl(alpha=0.99)
    print(f"\nMeasuring {NUM_FRAMES} frames (+{WARMUP_FRAMES} warm-up) ...")

    times = []
    try:
        for n in range(WARMUP_FRAMES + NUM_FRAMES):
            step_times = run_one_frame(cap, agc)
            if n >= WARMUP_FRAMES:
                times.append(step_times)
            print(f"\rframe {n + 1}/{WARMUP_FRAMES + NUM_FRAMES}", end="", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    times = np.array(times)
    with open("loop_times.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([s + " [s]" for s in STEPS])
        writer.writerows(times)
    print_results(times)
    print("\nTime of every frame saved to loop_times.csv")


if __name__ == '__main__':
    main_measurement()
