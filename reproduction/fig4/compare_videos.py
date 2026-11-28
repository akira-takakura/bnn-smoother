"""Compose two recorded checkpoints into a labelled comparison video."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np


METHODS = {"kbnn_onestep": "Proposed", "wagner_kbnn": "KBNN", "tagi": "TAGI", "replay_nn": "SGD"}
PANEL_SIZE = 320
PANEL_HEADER = 42
TITLE_HEIGHT = 44


def text(frame, value, x, y, scale=0.60):
    cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (238, 243, 248), 1, cv2.LINE_AA)


def render_checkpoint(rows, root, writer):
    with ExitStack() as stack:
        captures = [cv2.VideoCapture(str(root / row["video"])) for row in rows]
        for capture in captures:
            stack.callback(capture.release)
        if not all(capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == 20
                   for capture in captures):
            raise ValueError("All input recordings must be readable 20 fps MP4s")

        sample = rows[0]["samples_seen"]
        yaw = math.degrees(rows[0]["theta"])
        width, height = canvas_size(len(rows))
        board = np.full((height, width, 3), (27, 23, 19), dtype=np.uint8)
        text(board, f"Training samples: {sample}  |  yaw: {yaw:g} deg", 12, 28, 0.73)
        for index, row in enumerate(rows):
            x = (index % 2) * PANEL_SIZE
            y = TITLE_HEIGHT + (index // 2) * (PANEL_SIZE + PANEL_HEADER)
            result = "Succeeded" if row["success"] else "Did not finish"
            text(board, f"{METHODS[row['method']]}  |  {result}", x + 12, y + 27)

        finished = [False] * len(captures)
        while next_frame(captures, finished, board):
            writer.write(board)
        for _ in range(20):
            writer.write(board)


def next_frame(captures, finished, board):
    advanced = False
    for index, capture in enumerate(captures):
        if finished[index]:
            continue
        ok, frame = capture.read()
        if not ok:
            finished[index] = True
            continue
        x = (index % 2) * PANEL_SIZE
        y = TITLE_HEIGHT + PANEL_HEADER + (index // 2) * (PANEL_SIZE + PANEL_HEADER)
        board[y:y + PANEL_SIZE, x:x + PANEL_SIZE] = cv2.resize(frame, (PANEL_SIZE, PANEL_SIZE))
        advanced = True
    return advanced


def canvas_size(method_count):
    panel_rows = (method_count + 1) // 2
    return 2 * PANEL_SIZE, TITLE_HEIGHT + panel_rows * (PANEL_SIZE + PANEL_HEADER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results.json from the recorded rollout")
    parser.add_argument("output", type=Path, help="output MP4")
    args = parser.parse_args()
    rows = json.loads(args.results.read_text(encoding="utf-8"))["rows"]
    identities = {(r["seed"], r["task"], r["episode"], r["initial_state_index"]) for r in rows}
    checkpoints = sorted({r["samples_seen"] for r in rows})
    recorded_methods = {r["method"] for r in rows}
    methods = [method for method in METHODS if method in recorded_methods]
    by_key = {(r["samples_seen"], r["method"]): r for r in rows}
    expected = {(step, method) for step in checkpoints for method in methods}
    if (len(identities) != 1 or len(checkpoints) != 2 or len(methods) < 2
            or len(rows) != len(expected) or by_key.keys() != expected):
        parser.error("expected the same methods at two checkpoints for one episode and initial state")

    temporary = args.output.with_suffix(".partial.mp4")
    size = canvas_size(len(methods))
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), 20, size)
    if not writer.isOpened():
        parser.error(f"could not open {temporary} for writing")
    try:
        for step in checkpoints:
            render_checkpoint([by_key[step, method] for method in methods], args.results.parent,
                              writer)
        writer.release()
        temporary.replace(args.output)
    finally:
        writer.release()
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
